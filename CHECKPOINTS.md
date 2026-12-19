# Stage 01–10 Pipeline Checkpoints

Master ledger of all `479` checkpoints across Stages `01`–`10` in the OpenBind Blind Challenge 1 workflow.
It mirrors [`results/audit/checkpoint_manifest.json`](results/audit/checkpoint_manifest.json), built and verified offline by [`scripts/build_checkpoint_manifest.py`](scripts/build_checkpoint_manifest.py).
Browse directory layouts in [`data/README.md`](data/README.md) and [`results/README.md`](results/README.md); find execution commands in [`WALKTHROUGH.md`](WALKTHROUGH.md) and stage guides under [`stages/`](stages/README.md).

## Storage Classes and Manifest Summary

Every entry in [`results/audit/checkpoint_manifest.json`](results/audit/checkpoint_manifest.json) (`schema_version: 1.0.0`) belongs to one of three storage classes:

| Storage Class | Entries | Total Bytes | Footprint | Tracking & Verification |
|---|---:|---:|---|---|
| `git_tracked` | `449` | `41,459,205` | `41.46 MB` (`39.54 MiB`) | Committed under `data/` and `results/`; SHA-256 and byte sizes verified on disk. |
| `release_asset` | `7` | `268,714,235` | `268.71 MB` (`256.27 MiB`) | Large external `.zip`/`.tar.gz` archives on GitHub Releases; pinned by 64-hex SHA-256 and bytes. |
| `generated_on_demand` | `23` | — | Regenerated or supplied locally | `mode=full_gpu` raw exports, full receptor/soak mirrors, Mol\* scenes, replay intermediates, and externally supplied gitignored post-mortem inputs (`sha256: null`). |
| **Total** | **`479`** | **`310,173,440`** | **`310.17 MB` (`295.80 MiB`)** | Verified offline by `pixi run -e dev python scripts/build_checkpoint_manifest.py --check`. |

The `git_tracked` set covers 100% of Git-tracked files under `data/` and `results/` except `.gitkeep` placeholders, Markdown guides (`*.md`), and `results/audit/checkpoint_manifest.json` itself.

## Quick Stage Navigation

| Stage | Rules | Docs | Total | Tracked | Release | On-Demand | Primary Artifacts |
|---|---|---|---:|---:|---:|---:|---|
| [**01**](#stage-01--input-acquisition-and-offline-msa-provenance) | [`01_data.smk`](workflow/rules/01_data.smk) | [`01`](stages/01_data/README.md) | `24` | `20` | `0` | `4` | [`provsnap`](https://github.com/scienting/provsnap) locks, `195-aa` MSA cache, `7H2O`, `29HN`, Blind-400 CSV |
| [**02**](#stage-02--native-frame-structure-analysis-and-mol-exports) | [`02_structure_analysis.smk`](workflow/rules/02_structure_analysis.smk) | [`02`](stages/02_structure_analysis/README.md) | `18` | `17` | `0` | `1` | `15` processed Parquets, `crystallographic_stats.json`, `solvent_channels_summary.json`, Mol\* scenes |
| [**03**](#stage-03--closed-p4_3-2-2-holo-library-and-zikv-bench-142) | [`03_holo_library.smk`](workflow/rules/03_holo_library.smk) | [`03`](stages/03_holo_library/README.md) | `226` | `223` | `0` | `3` | `CATALOG.csv`, `187` S1 ligands, receptors, `ZIKV-Bench-142`, `10` OpenStructure (OST `2.12.0`) parity JSONs |
| [**04**](#stage-04--blind-400-triage-splits-receptor-mapping-and-ligand-prep) | [`04_triage_and_splits.smk`](workflow/rules/04_triage_and_splits.smk) | [`04`](stages/04_triage_and_splits/README.md) | `12` | `12` | `0` | `0` | Blind-400 triage & routing map, `benchmark_splits.json`, compatibility & `pH 4.8` prep audit |
| [**05**](#stage-05--conserved-waters-mscs-hotspots-protomers-and-soak-shells) | [`05_soak_and_hotspots.smk`](workflow/rules/05_soak_and_hotspots.smk) | [`05`](stages/05_soak_and_hotspots/README.md) | `15` | `13` | `0` | `2` | `154`-receptor waters, `131`-DMSO hotspots, `175` protomers, `7` soak shells, 6-span wall |
| [**06**](#stage-06--track-1-semiempirical-qm-trunk) | [`06_physics_trunk.smk`](workflow/rules/06_physics_trunk.smk) | [`06`](stages/06_physics_trunk/README.md) | `4` | `1` | `0` | `3` | `track1_physics_trunk.zip` (`cQM-IntCycle` frozen trunk) |
| [**07**](#stage-07--dual-engine-co-folding-and-a5-fragment-merges) | [`07_cofolding.smk`](workflow/rules/07_cofolding.smk) | [`07`](stages/07_cofolding/README.md) | `146` | `138` | `6` | `2` | `6` co-fold chunk tarballs (`5,560` CIFs) & manifests, `81` `A5` SDFs, Batch-0 validation |
| [**08**](#stage-08--core-v22-consensus-selection-and-submission-assembly) | [`08_assembly.smk`](workflow/rules/08_assembly.smk) | [`08`](stages/08_assembly/README.md) | `6` | `3` | `1` | `2` | `submission.zip`, `submission.telemetry.json`, `base_assembly.telemetry.json`, `base_assembly.zip` |
| [**09**](#stage-09--independent-certification-and-provenance-audits) | [`09_verification.smk`](workflow/rules/09_verification.smk) | [`09`](stages/09_verification/README.md) | `3` | `2` | `0` | `1` | `MODEL_PROVENANCE.json`, `submission_leaderboard.json`, verification sentinel |
| [**10**](#stage-10-opt-in--falsification-and-receptor-state-prior-audits) | [`10_audits.smk`](workflow/rules/10_audits.smk) | [`10`](stages/10_audits/README.md) | `25` | `20` | `0` | `5` | `stage0_verdict.json`, `pocket_prior_summary.json`, `blind400_prospective_risk_triage.csv`, `track1_physics_trunk_posebusters.json`, `cofold_pool_posebusters.json`, `11` `postmortem_*.parquet` tables, `postmortem_summary.json` |

## Companion Release Assets (`7` External Archives)

Git ignores these seven large binary archives (`.gitignore`); GitHub Releases distributes them alongside the repository.
GitHub Releases also mirrors both Git-tracked release archives: the frozen Track-1 physics trunk [`results/releases/track1_physics_trunk.zip`](results/releases/track1_physics_trunk.zip) (`sha256: a9272c59fc0b`, `12,283,020` bytes, Stage `06`) and the certified final archive [`results/releases/submission.zip`](results/releases/submission.zip) (`sha256: 730f804fb3f5`, `11,903,553` bytes, Stage `08`).
Both [`results/audit/checkpoint_manifest.json`](results/audit/checkpoint_manifest.json) and [`results/audit/MODEL_PROVENANCE.json`](results/audit/MODEL_PROVENANCE.json) pin all nine archive 64-character SHA-256 digests.
[`config/workflow.yaml`](config/workflow.yaml) pins the three `.zip` archives, while [`results/cofold_chunks/SHA256SUMS.txt`](results/cofold_chunks/SHA256SUMS.txt) pins the six co-fold tarballs plus `18` chunk JSONs.
The `ob1_stage2_chunk0*` prefix preserves historical Stage-2 Colab naming verbatim so tarball digests match `SHA256SUMS.txt` byte-for-byte.
Here, those chunks form Stage `07`.

| Stage | Rule | Target Path | SHA-256 (12) | Bytes | Description |
|---|---|---|---:|---:|---|
| `07` | `run_cofold_chunk` | `results/cofold_chunks/ob1_stage2_chunk00_analysis/ob1_stage2_chunk00_raw_cofold_outputs.tar.gz` | `db3766a15765` | `43,151,683` | Chunk `00` raw co-fold CIF tarball (`47 × 20` poses). |
| `07` | `run_cofold_chunk` | `results/cofold_chunks/ob1_stage2_chunk01_analysis/ob1_stage2_chunk01_raw_cofold_outputs.tar.gz` | `6fa79ea72ddf` | `43,450,290` | Chunk `01` raw co-fold CIF tarball (`47 × 20` poses). |
| `07` | `run_cofold_chunk` | `results/cofold_chunks/ob1_stage2_chunk02_analysis/ob1_stage2_chunk02_raw_cofold_outputs.tar.gz` | `ae4a5e419bff` | `43,577,731` | Chunk `02` raw co-fold CIF tarball (`47 × 20` poses). |
| `07` | `run_cofold_chunk` | `results/cofold_chunks/ob1_stage2_chunk03_analysis/ob1_stage2_chunk03_raw_cofold_outputs.tar.gz` | `1d74b96596b4` | `43,577,851` | Chunk `03` raw co-fold CIF tarball (`47 × 20` poses). |
| `07` | `run_cofold_chunk` | `results/cofold_chunks/ob1_stage2_chunk04_analysis/ob1_stage2_chunk04_raw_cofold_outputs.tar.gz` | `c1e2b767daf7` | `43,402,030` | Chunk `04` raw co-fold CIF tarball (`47 × 20` poses). |
| `07` | `run_cofold_chunk` | `results/cofold_chunks/ob1_stage2_chunk05_analysis/ob1_stage2_chunk05_raw_cofold_outputs.tar.gz` | `fca9582c903c` | `39,649,998` | Chunk `05` raw co-fold CIF tarball (`43 × 20` poses). |
| `08` | `assemble_base` | `results/releases/base_assembly.zip` | `2eeebd3e9144` | `11,904,652` | Stage-08 400-target base assembly (`CORE v2.2` + Hybrid cascade). |

For byte-exact CPU replay (`mode=replay`), download the six `ob1_stage2_chunk0{0..5}_raw_cofold_outputs.tar.gz` tarballs into the relative paths above (or rebuild them under `mode=full_gpu`); [`results/releases/track1_physics_trunk.zip`](results/releases/track1_physics_trunk.zip) is already tracked in Git.
Skip `base_assembly.zip` unless replaying Stage `08` hygiene against the frozen pre-hardening base directly.

## Selective Receptor Tracking Policy

Git tracks only the reference, medoid, and Track-1 receptor files required for `mode=replay` and offline `pytest` checks.
Leaving the remaining `154`-receptor pools and mmCIF symlink targets on demand avoids `~124.6 MB` of redundant structural payloads (`17.25 + 39.38 + 35.99 + 31.96 MB`).
See [`data/README.md`](data/README.md#why-four-receptor-paths-exist-dataholo_library) for atom-level composition across the four receptor paths:

- **Pre-standardization panel ([`data/holo_library/receptors/`](data/holo_library/receptors/)):** All `5` `P4_3 2 2` states (`7H1T`, `7H26`, `7H2O`, `7IA8`, `7ZLC`).
- **Standardized WT pool ([`data/holo_library/receptors_154/`](data/holo_library/receptors_154/)):** `10` of `154` PDBs (`7` clean medoids/ref + `3` non-banned Track-1 receptors `7H1J`, `7H2R`, `7HOL`); skips `144` files (`17.25 MB`).
- **Crystal-soak shells ([`data/holo_library/receptors_soak_ph48/`](data/holo_library/receptors_soak_ph48/)):** `7` of `154` `pH 4.8` shells required by [`scripts/select_and_assemble.py`](scripts/select_and_assemble.py) and [`scripts/build_fragment_merges.py`](scripts/build_fragment_merges.py); skips `147` files (`39.38 MB`).
- **On-demand pools (`mode=full_gpu`):** `data/holo_library/receptors_prot_ph48/*.pdb` (`154` Track-B `pH 4.8` PDBs, `35.99 MB`) and `data/holo_library/mmcif_categorized/{apo,holo_*,non_protease,homologs_flavivirus}/**/*.cif.gz` (`243` relative symlinks indexed in [`CATALOG.csv`](data/holo_library/mmcif_categorized/CATALOG.csv), `31.96 MB` raw target footprint).

## Stage-by-Stage Checkpoint Index

### Stage 01 — Input Acquisition and Offline MSA Provenance

**Rules:** [`workflow/rules/01_data.smk`](workflow/rules/01_data.smk) · **Docs:** [`stages/01_data/README.md`](stages/01_data/README.md) · **Manifest Entries:** `24` (`20 git_tracked`, `4 generated_on_demand`)

| Class | Rule | Path | SHA-256 (12) | Bytes | Description |
|---|---|---|---:|---:|---|
| `git_tracked` | `fetch_provsnap_dataset` | [`data/manifests/openbind1_inputs.toml`](data/manifests/openbind1_inputs.toml) | `fd71e09dcdfc` | `512` | [`provsnap`](https://github.com/scienting/provsnap) recipe for ZIKV PDBs + Blind-400 inputs. |
| `git_tracked` | `fetch_provsnap_dataset` | [`data/manifests/openbind1_inputs.lock`](data/manifests/openbind1_inputs.lock) | `81e9265649ff` | `16,333` | [`provsnap`](https://github.com/scienting/provsnap) lockfile (`711` files total: `708` RCSB ZIKV files + `3` Hugging Face files incl. Blind-400 CSV). |
| `git_tracked` | `fetch_provsnap_dataset` | [`data/manifests/zikv_pdb_ids.txt`](data/manifests/zikv_pdb_ids.txt) | `ee3a95b49a81` | `3,081` | Pinned RCSB PDB ID list (`237` ZIKV depositions). |
| `git_tracked` | `fetch_provsnap_dataset` | [`data/manifests/flavivirus_homolog_holo.toml`](data/manifests/flavivirus_homolog_holo.toml) | `8125759a8994` | `340` | [`provsnap`](https://github.com/scienting/provsnap) recipe (`6` flavivirus homolog holos). |
| `git_tracked` | `fetch_provsnap_dataset` | [`data/manifests/flavivirus_homolog_holo.lock`](data/manifests/flavivirus_homolog_holo.lock) | `3b3b66c987c1` | `7,394` | [`provsnap`](https://github.com/scienting/provsnap) lockfile (`28` homolog files). |
| `git_tracked` | `fetch_provsnap_dataset` | [`data/manifests/flavivirus_homolog_pdb_ids.txt`](data/manifests/flavivirus_homolog_pdb_ids.txt) | `fbfddde590ea` | `78` | Pinned PDB ID list (`6` flavivirus homologs). |
| `git_tracked` | `fetch_provsnap_dataset` | [`data/manifests/zikv_ccd.toml`](data/manifests/zikv_ccd.toml) | `2c0082e58607` | `187` | [`provsnap`](https://github.com/scienting/provsnap) recipe for ZIKV CCD definitions. |
| `git_tracked` | `fetch_provsnap_dataset` | [`data/manifests/zikv_ccd.lock`](data/manifests/zikv_ccd.lock) | `93c1bb0796eb` | `12,941` | [`provsnap`](https://github.com/scienting/provsnap) lockfile (`216` RCSB CCD files). |
| `git_tracked` | `verify_msa_cache` | [`data/msa/195aa/manifest.json`](data/msa/195aa/manifest.json) | `dca65867c236` | `1,105` | SHA-256 manifest pinning all `4` offline `195-aa` `.a3m` files. |
| `git_tracked` | `verify_msa_cache` | [`chain_A/non_pairing.a3m`](data/msa/195aa/chain_A/non_pairing.a3m) & [`colabfold_main.a3m`](data/msa/195aa/chain_A/colabfold_main.a3m) | `ffff4e51023a` | `7,018` × `2` | Chain A (`NS2B 50–88`) unpaired `.a3m` + symlink (`2` entries). |
| `git_tracked` | `verify_msa_cache` | [`chain_A/pairing.a3m`](data/msa/195aa/chain_A/pairing.a3m) & [`colabfold_paired.a3m`](data/msa/195aa/chain_A/colabfold_paired.a3m) | `2e078d02b44f` | `7,907` × `2` | Chain A (`NS2B 50–88`) paired `.a3m` + symlink (`2` entries). |
| `git_tracked` | `verify_msa_cache` | [`chain_B/non_pairing.a3m`](data/msa/195aa/chain_B/non_pairing.a3m) & [`colabfold_main.a3m`](data/msa/195aa/chain_B/colabfold_main.a3m) | `e0285093e451` | `41,369` × `2` | Chain B (`NS3 16–171`) unpaired `.a3m` + symlink (`2` entries). |
| `git_tracked` | `verify_msa_cache` | [`chain_B/pairing.a3m`](data/msa/195aa/chain_B/pairing.a3m) & [`colabfold_paired.a3m`](data/msa/195aa/chain_B/colabfold_paired.a3m) | `3788aec15e1d` | `24,502` × `2` | Chain B (`NS3 16–171`) paired `.a3m` + symlink (`2` entries). |
| `git_tracked` | `bootstrap_reference_7h2o` | [`data/holo_library/ref_7h2o_canonical.pdb`](data/holo_library/ref_7h2o_canonical.pdb) | `cb6d8e4f6ac9` | `119,799` | Canonical `195-aa` (`1,476`-atom) `7H2O` PDB (`== receptors_154/7H2O.pdb`). |
| `git_tracked` | `standalone_pinned_input` | [`data/holo_library/pdb_000029hn.cif.gz`](data/holo_library/pdb_000029hn.cif.gz) | `b5cbb0970076` | `95,238` | Offline apo `P4_3 2 2` lattice fixture (`29HN`, `1.774 Å`). |
| `git_tracked` | `standalone_pinned_input` | [`data/triage/openbind-blind-challenge-1-TEST-BLINDED.csv`](data/triage/openbind-blind-challenge-1-TEST-BLINDED.csv) | `084ee90d1ee3` | `24,204` | Official OpenBind Blind Challenge 1 SMILES CSV (`400` ligands). |
| `generated_on_demand` | `fetch_provsnap_dataset` | `data/raw/{openbind1_inputs,flavivirus_homolog_holo,zikv_ccd}/**` | — | — | `3` [`provsnap`](https://github.com/scienting/provsnap) raw export dirs (`955` files, `~246 MB`). |
| `generated_on_demand` | `verify_provenance` | `logs/01_provenance_verified.ok` | — | — | Stage-01 lockfile, raw export, and MSA verification sentinel. |

### Stage 02 — Native-Frame Structure Analysis and Mol\* Exports

**Rules:** [`workflow/rules/02_structure_analysis.smk`](workflow/rules/02_structure_analysis.smk) · **Docs:** [`stages/02_structure_analysis/README.md`](stages/02_structure_analysis/README.md) · **Manifest Entries:** `18` (`17 git_tracked`, `1 generated_on_demand`)

| Class | Rule | Path | SHA-256 (12) | Bytes | Description |
|---|---|---|---:|---:|---|
| `git_tracked` | `analyze_raw_structures` | [`alignment_transforms.parquet`](data/processed/alignment_transforms.parquet) | `2b982dd955b3` | `38,383` | Rigid-body Kabsch transforms into canonical `7H2O` frame. |
| `git_tracked` | `analyze_raw_structures` | [`blind400_physicochemical.parquet`](data/processed/blind400_physicochemical.parquet) | `4c00cea006d1` | `30,206` | Physicochemical descriptors across all `400` blind ligands. |
| `git_tracked` | `analyze_raw_structures` | [`blinded_ligand_triage.parquet`](data/processed/blinded_ligand_triage.parquet) | `f83039539d57` | `15,558` | Initial Stage-02 blinded ligand similarity table (diff audit). |
| `git_tracked` | `analyze_raw_structures` | [`conserved_water_network.parquet`](data/processed/conserved_water_network.parquet) | `a8b0f8f25ff1` | `11,785` | Crystallographic water occupancy clusters across `P4_3 2 2`. |
| `git_tracked` | `analyze_raw_structures` | [`crystal_ligands_physicochemical.parquet`](data/processed/crystal_ligands_physicochemical.parquet) | `429dd73a9871` | `22,260` | Physicochemical descriptors across ZIKV crystal ligands. |
| `git_tracked` | `analyze_raw_structures` | [`experimental_methods_audit.parquet`](data/processed/experimental_methods_audit.parquet) | `843acd143724` | `34,148` | Resolution, crystallization pH, space group, and release dates. |
| `git_tracked` | `analyze_raw_structures` | [`ligand_density_quality.parquet`](data/processed/ligand_density_quality.parquet) | `9bdcc91fe462` | `38,680` | Real-space density quality (`RSCC`, `EDIAm`, occ, `B`-factors). |
| `git_tracked` | `analyze_raw_structures` | [`ligand_interactions.parquet`](data/processed/ligand_interactions.parquet) | `bafe42a34e1c` | `19,310` | Native-frame H-bond, salt-bridge, and pi-stacking table. |
| `git_tracked` | `analyze_raw_structures` | [`ns3_lattice_and_open_shift.parquet`](data/processed/ns3_lattice_and_open_shift.parquet) | `985fe87dc25f` | `4,084` | Lattice packing and closed-vs-open conformational shifts. |
| `git_tracked` | `analyze_raw_structures` | [`p4322_holo_ligands.parquet`](data/processed/p4322_holo_ligands.parquet) | `08279c0e81ac` | `7,286` | Non-covalent `P4_3 2 2` S1 orthosteric holo ligands. |
| `git_tracked` | `analyze_raw_structures` | [`p4322_residue_contacts.parquet`](data/processed/p4322_residue_contacts.parquet) | `b6b8f8a32718` | `1,881` | Per-residue heavy-atom contact frequencies (`P4_3 2 2`). |
| `git_tracked` | `analyze_raw_structures` | [`pocket_plasticity.parquet`](data/processed/pocket_plasticity.parquet) | `7a48f8848b53` | `124,661` | `Tyr161`, `Asp129`, and NS2B conformational classifications. |
| `git_tracked` | `analyze_raw_structures` | [`residue_rmsf.parquet`](data/processed/residue_rmsf.parquet) | `06c5dc3cc7d0` | `13,004` | Per-residue heavy-atom/`CA` RMSF and normalized `B`-factors. |
| `git_tracked` | `analyze_raw_structures` | [`solvent_cosolvent_inventory.parquet`](data/processed/solvent_cosolvent_inventory.parquet) | `e60c90a1560b` | `17,974` | Orthosteric DMSO, sulfate, and cosolvent inventory. |
| `git_tracked` | `analyze_raw_structures` | [`zikv_entries_catalog.parquet`](data/processed/zikv_entries_catalog.parquet) | `c719aa7cb34b` | `13,824` | Master RCSB catalog of ZIKV depositions with release dates. |
| `git_tracked` | `analyze_raw_structures` | [`results/audit/crystallographic_stats.json`](results/audit/crystallographic_stats.json) | `dba5367b92c8` | `16,083` | Summary crystallographic statistics JSON for reports. |
| `git_tracked` | `export_molstar_channels` | [`results/molstar/channels/solvent_channels_summary.json`](results/molstar/channels/solvent_channels_summary.json) | `a4d2ad379dd7` | `3,807` | `P4_3 2 2` `7H2O` solvent-channel percolation and pocket-access geometry summary. |
| `generated_on_demand` | `export_molstar_{ensembles,pocket_features,density,channels}` | `results/molstar/**` | — | — | Styled Mol\* `.mvsx` scenes, CCP4 maps, and channels (`~19 MB`; JSON summary tracked above). |

### Stage 03 — Closed `P4_3 2 2` Holo Library and `ZIKV-Bench-142`

**Rules:** [`workflow/rules/03_holo_library.smk`](workflow/rules/03_holo_library.smk) · **Docs:** [`stages/03_holo_library/README.md`](stages/03_holo_library/README.md) · **Manifest Entries:** `226` (`223 git_tracked`, `3 generated_on_demand`)

| Class | Rule | Path | SHA-256 (12) | Bytes | Description |
|---|---|---|---:|---:|---|
| `git_tracked` | `categorize_mmcifs` | [`mmcif_categorized/CATALOG.csv`](data/holo_library/mmcif_categorized/CATALOG.csv) | `17c726e0a4a7` | `70,263` | `243`-row categorization of ZIKV + homolog mmCIFs. |
| `git_tracked` | `build_holo_library` | [`s1_holo_catalog.csv`](data/holo_library/s1_holo_catalog.csv) | `7e3de198f720` | `51,386` | `187`-entry clean S1 orthosteric holo catalog (`7H2O` frame). |
| `git_tracked` | `build_holo_library` | [`s1_holo_catalog.json`](data/holo_library/s1_holo_catalog.json) | `19e5366f51b3` | `176,001` | Structured JSON companion to `s1_holo_catalog.csv`. |
| `git_tracked` | `build_holo_library` | [`aligned_s1_ligands/`](data/holo_library/aligned_s1_ligands/) (`187` `.sdf`) | *in manifest* | `442,372` | All `187` `7H2O`-aligned S1 holo ligand template SDFs. |
| `git_tracked` | `build_holo_library` | [`receptors/`](data/holo_library/receptors/) (`5` `.pdb`) | *in manifest* | `599,400` | Pre-standardization `5`-state `P4_3 2 2` panel (`7H1T`, `7H26`, `7H2O`, `7IA8`, `7ZLC`). |
| `git_tracked` | `build_holo_library` | [`p4322_symmetry_wall.pdb`](data/holo_library/p4322_symmetry_wall.pdb) | `a792a199508b` | `7,209` | Untrimmed `84`-atom `P4_3 2 2` symmetry-mate pocket wall PDB. |
| `git_tracked` | `build_holo_library` | [`p4322_symmetry_wall.json`](data/holo_library/p4322_symmetry_wall.json) | `ed2cfc282bc3` | `7,095` | Metadata and provenance JSON for untrimmed symwall. |
| `git_tracked` | `build_holo_library` | [`water_sites.json`](data/holo_library/water_sites.json) | `30bfa2f9d1a9` | `8,587` | Canonical conserved crystallographic water sites (`7H2O`). |
| `git_tracked` | `build_benchmark_142` | [`data/benchmark_142/targets.csv`](data/benchmark_142/targets.csv) | `0cceb2d798aa` | `55,111` | Frozen `142`-target non-covalent `ZIKV-Bench-142` catalog. |
| `git_tracked` | `standalone_prepare_msa_and_ost` | [`data/benchmark_142/ost_parity/`](data/benchmark_142/ost_parity/) (`10` JSONs) | *in manifest* | `63,120` | `10` OpenStructure `2.12.0` ground-truth parity JSONs. |
| `git_tracked` | `standardize_receptors` | [`receptors_154/`](data/holo_library/receptors_154/) (`10` `.pdb`) | *in manifest* | `1,197,990` | Tracked subset (`7` medoids + `3` Track-1) of `154` `1,476`-atom PDBs. |
| `git_tracked` | `standardize_receptors` | [`p4322_154_lddt_lp_rank.csv`](data/holo_library/p4322_154_lddt_lp_rank.csv) | `8fbcdc291a9d` | `36,859` | `154` standardized WT `P4_3 2 2` receptors ranked by LOO `LDDT-LP`. |
| `git_tracked` | `standardize_receptors` | [`p4322_symmetry_wall_trimmed80.pdb`](data/holo_library/p4322_symmetry_wall_trimmed80.pdb) | `9c849172f998` | `6,804` | Trimmed `80`-atom `P4_3 2 2` wall (`D:GLU66` stripped; `0/154` clashes). |
| `git_tracked` | `standardize_receptors` | [`p4322_symmetry_wall_trimmed80.json`](data/holo_library/p4322_symmetry_wall_trimmed80.json) | `ef59aeb90680` | `9,141` | Metadata JSON companion to trimmed `80`-atom symwall. |
| `git_tracked` | `standardize_receptors` | [`receptor_standardization_telemetry.json`](data/holo_library/receptor_standardization_telemetry.json) | `89cd54311c28` | `47,925` | `154`-receptor standardization, `29HN` parity, and QC telemetry. |
| `generated_on_demand` | `categorize_mmcifs` | `data/holo_library/mmcif_categorized/{apo,holo_*,...}/**/*.cif.gz` | — | — | Categorized gzipped mmCIF symlink mirror (`243` entries in `CATALOG.csv`, `31.96 MB` target footprint). |
| `generated_on_demand` | `standardize_receptors` | `data/holo_library/receptors_154/*.pdb (remaining 144)` | — | — | Remaining `144` standardized `P4_3 2 2` PDBs (`17.25 MB`). |
| `generated_on_demand` | `build_benchmark_142` | `data/benchmark_142/{native_complexes,native_ligands,splits.json}` | — | — | Extracted native `ZIKV-Bench-142` PDBs, SDFs, and base splits. |

### Stage 04 — Blind-400 Triage, Splits, Receptor Mapping, and Ligand Prep

**Rules:** [`workflow/rules/04_triage_and_splits.smk`](workflow/rules/04_triage_and_splits.smk) · **Docs:** [`stages/04_triage_and_splits/README.md`](stages/04_triage_and_splits/README.md) · **Manifest Entries:** `12` (`12 git_tracked`, `0 generated_on_demand`)

| Class | Rule | Path | SHA-256 (12) | Bytes | Description |
|---|---|---|---:|---:|---|
| `git_tracked` | `build_triage` | [`data/triage/blind400_triage.csv`](data/triage/blind400_triage.csv) | `21ecee7d7cc7` | `159,457` | Clean S1-only Blind-400 triage table (`T1`–`T3`/`F1`–`F2`). |
| `git_tracked` | `build_triage` | [`data/triage/blind400_triage.json`](data/triage/blind400_triage.json) | `0cca7c4b3449` | `2,199,329` | Full Stage-04 triage JSON & SHA provenance record. |
| `git_tracked` | `build_benchmark_splits` | [`data/benchmark_142/benchmark_splits.json`](data/benchmark_142/benchmark_splits.json) | `396943d6b5ab` | `215,454` | Zero-leakage Crystal-LOO, Series-LOO, subgraph, and temporal splits. |
| `git_tracked` | `build_benchmark_splits` | [`data/benchmark_142/unseen17_manifest.csv`](data/benchmark_142/unseen17_manifest.csv) | `b2c3d5ec04b5` | `6,948` | Post-`2025-06-30` temporal OOD manifest (`17` clean S1 holos). |
| `git_tracked` | `map_receptors` | [`data/holo_library/receptor_mapping_per_target.csv`](data/holo_library/receptor_mapping_per_target.csv) | `efe2a8c2d3e1` | `645,320` | Receptor-mapping telemetry (`142 × 2 × 6 = 1,704` rows). |
| `git_tracked` | `map_receptors` | [`data/holo_library/receptor_mapping_summary.json`](data/holo_library/receptor_mapping_summary.json) | `173448f57c29` | `48,416` | Zero-leakage mapping policy benchmark and Diagnostic D2 summary. |
| `git_tracked` | `build_compatibility_matrix` | [`data/triage/blind400_starting_structure_map.csv`](data/triage/blind400_starting_structure_map.csv) | `2ae5fb15e34d` | `216,968` | Canonical Blind-400 routing map (`122` Track-1 vs. `278` Track-2). |
| `git_tracked` | `build_compatibility_matrix` | [`data/triage/bench142_compatibility.csv`](data/triage/bench142_compatibility.csv) | `2618899ed259` | `132,292` | `ZIKV-Bench-142` Crystal-LOO and Series-LOO compatibility (`284` rows). |
| `git_tracked` | `build_compatibility_matrix` | [`data/triage/compatibility_pair_telemetry.csv.gz`](data/triage/compatibility_pair_telemetry.csv.gz) | `f0b8b61f008b` | `479,374` | Pairwise 3D compatibility telemetry (`6,185` rows, gzipped). |
| `git_tracked` | `build_compatibility_matrix` | [`data/triage/compatibility_matrix_summary.json`](data/triage/compatibility_matrix_summary.json) | `32b5e41bd8df` | `30,386` | Aggregate Stage-04 compatibility summary and LOO leakage audit. |
| `git_tracked` | `audit_ligand_prep` | [`data/triage/ligand_prep_telemetry.csv`](data/triage/ligand_prep_telemetry.csv) | `58b8be02ce93` | `152,801` | `542`-ligand stereo and `pH 4.8` preparation telemetry. |
| `git_tracked` | `audit_ligand_prep` | [`data/triage/ligand_prep_audit.json`](data/triage/ligand_prep_audit.json) | `d70511ed8bc7` | `96,293` | Diagnostic D1 serialization/PoseBusters and prep summary. |

### Stage 05 — Conserved Waters, MSCS Hotspots, Protomers, and Soak Shells

**Rules:** [`workflow/rules/05_soak_and_hotspots.smk`](workflow/rules/05_soak_and_hotspots.smk) · **Docs:** [`stages/05_soak_and_hotspots/README.md`](stages/05_soak_and_hotspots/README.md) · **Manifest Entries:** `15` (`13 git_tracked`, `2 generated_on_demand`)

| Class | Rule | Path | SHA-256 (12) | Bytes | Description |
|---|---|---|---:|---:|---|
| `git_tracked` | `prepare_waters_and_ensemble` | [`water_manifest_154.json`](data/holo_library/water_manifest_154.json) | `52f41d0c6254` | `857,038` | Geometry-gated Tier-1/Tier-2 water manifest (`154` receptors). |
| `git_tracked` | `prepare_waters_and_ensemble` | [`five_state_ensemble_ablation.json`](data/holo_library/five_state_ensemble_ablation.json) | `18ede7e684a0` | `77,962` | OpenStructure `2.12.0`-exact `5`-state ensemble ablation JSON. |
| `git_tracked` | `build_mscs_hotspots` | [`zicpro_mscs_hotspots.json`](data/holo_library/zicpro_mscs_hotspots.json) | `ae6a1527827e` | `201,700` | `131`-DMSO (`0`-SO4) crystallographic MSCS hotspot map (`7H2O`). |
| `git_tracked` | `prepare_protomers` | [`protomer_pairs_175.json`](data/triage/protomer_pairs_175.json) | `79409f6cf7f3` | `109,674` | `175` `pKa`-ambiguous Blind-400 protomer pairs (`58b8be02ce93`). |
| `git_tracked` | `prepare_protomers` | [`ring_nh_tautomers_blind400.json`](data/triage/ring_nh_tautomers_blind400.json) | `d3e48333757b` | `36,823` | Asymmetric ring-NH tautomer table (`82` `pH 4.8` + `3` deprot). |
| `git_tracked` | `build_soak_shells` | [`p4322_symwall_6span_capped.pdb`](data/holo_library/p4322_symwall_6span_capped.pdb) | `9de7fb389398` | `15,571` | ACE/NME-capped 6-span `P4_3 2 2` wall (`35` res, `195` atoms). |
| `git_tracked` | `build_soak_shells` | [`receptors_soak_ph48/`](data/holo_library/receptors_soak_ph48/) (`7` `.pdb`) | *in manifest* | `1,875,384` | `7` tracked `pH 4.8` soak shells (`267,912` B each; medoids+ref). |
| `generated_on_demand` | `prepare_protomers` | `data/holo_library/receptors_prot_ph48/*.pdb` | — | — | Full `154` OpenMM Track-B (`pH 4.8`) protonated receptor PDBs (`35.99 MB`). |
| `generated_on_demand` | `build_soak_shells` | `data/holo_library/receptors_soak_ph48/*.pdb (remaining 147)` | — | — | Remaining `147` `pH 4.8` soak-shell PDBs (`39.38 MB`). |

### Stage 06 — Track-1 Semiempirical QM Trunk

**Rules:** [`workflow/rules/06_physics_trunk.smk`](workflow/rules/06_physics_trunk.smk) · **Docs:** [`stages/06_physics_trunk/README.md`](stages/06_physics_trunk/README.md) · **Manifest Entries:** `4` (`1 git_tracked`, `3 generated_on_demand`)

| Class | Rule | Path | SHA-256 (12) | Bytes | Description |
|---|---|---|---:|---:|---|
| `git_tracked` | `build_track1_physics_trunk` | [`results/releases/track1_physics_trunk.zip`](results/releases/track1_physics_trunk.zip) | `a9272c59fc0b` | `12,283,020` | Track-1 `cQM-IntCycle` (`GFN2-xTB+ALPB`) 400-target frozen trunk (`S5`; also mirrored on GitHub Releases). |
| `generated_on_demand` | `build_track1_physics_trunk` | `data/interim/track1_physics/**` | — | — | Intermediate Track-1 cutout and `xtb` scratch (`mode=full_gpu`). |
| `generated_on_demand` | `build_track1_physics_trunk` | `results/releases/track1_physics_trunk.telemetry.json` | — | — | Track-1 physics build telemetry JSON (`mode=full_gpu`). |
| `generated_on_demand` | `verify_track1_physics_trunk` | `logs/06_physics_trunk_verified.ok` | — | — | Stage-06 Track-1 trunk SHA-256 verification sentinel. |

### Stage 07 — Dual-Engine Co-Folding and A5 Fragment Merges

**Rules:** [`workflow/rules/07_cofolding.smk`](workflow/rules/07_cofolding.smk) · **Docs:** [`stages/07_cofolding/README.md`](stages/07_cofolding/README.md) · **Manifest Entries:** `146` (`138 git_tracked`, `6 release_asset`, `2 generated_on_demand`)

| Class | Rule | Path | SHA-256 (12) | Bytes | Description |
|---|---|---|---:|---:|---|
| `git_tracked` | `verify_cofold_chunks` | [`results/cofold_chunks/SHA256SUMS.txt`](results/cofold_chunks/SHA256SUMS.txt) | `18dead65e6e2` | `3,012` | Immutable SHA-256 ledger (`6` tarballs + `18` chunk JSONs). |
| `git_tracked` | `run_cofold_chunk` | [`results/cofold_chunks/`](results/cofold_chunks/) `ob1_stage2_chunk0{0..5}_analysis/*` (`54` files) | *in manifest* | `1,370,885` | `9`/chunk: manifest, runner YAML, summary, `3` inputs, `3` telemetry JSONs. |
| `git_tracked` | `build_fragment_merges` | [`a5_merges_blind400_manifest.json`](results/poses/a5_merges_blind400/a5_merges_blind400_manifest.json) | `bf06baa913dd` | `234,263` | Manifest indexing all `81` `A5` two-fragment tie-breaker SDFs. |
| `git_tracked` | `build_fragment_merges` | [`results/poses/a5_merges_blind400/`](results/poses/a5_merges_blind400/) (`81` `*_a5.sdf`) | *in manifest* | `190,285` | All `81` `A5` two-fragment merge candidate SDFs. |
| `git_tracked` | `standalone_validate_batch0` | [`results/poses/batch0_cofold_validation.json`](results/poses/batch0_cofold_validation.json) | `55d57e4dec12` | `27,942` | Post-cutoff Batch-0 (`5` `P4_3 2 2` crystals) co-fold validation. |
| `release_asset` | `run_cofold_chunk` | `results/cofold_chunks/ob1_stage2_chunk0{0..5}_analysis/*_raw_cofold_outputs.tar.gz` (`6`) | *see above* | `256,809,583` | `6` immutable raw co-fold mmCIF + confidence JSON tarballs (`5,560` CIFs). |
| `generated_on_demand` | `run_cofold_chunk` | `results/cofold_chunks/ob1_stage2_chunk0{0..5}_analysis/{exported_pdbs/**,...}` | — | — | Optional Colab exported PDBs and GPU logs (never read in replay). |
| `generated_on_demand` | `verify_cofold_chunks` | `logs/07_cofold_chunks_verified.ok` | — | — | Stage-07 6-chunk co-fold tarball SHA-256 verification sentinel. |

### Stage 08 — `CORE v2.2` Consensus Selection and Submission Assembly

**Rules:** [`workflow/rules/08_assembly.smk`](workflow/rules/08_assembly.smk) · **Docs:** [`stages/08_assembly/README.md`](stages/08_assembly/README.md) · **Manifest Entries:** `6` (`3 git_tracked`, `1 release_asset`, `2 generated_on_demand`)

| Class | Rule | Path | SHA-256 (12) | Bytes | Description |
|---|---|---|---:|---:|---|
| `git_tracked` | `assemble_base` | [`results/releases/base_assembly.telemetry.json`](results/releases/base_assembly.telemetry.json) | `41451b54949b` | `693,935` | Intermediate `400`-target Stage-08 base assembly telemetry (`CORE v2.2` + Hybrid cascade). |
| `git_tracked` | `build_submission` | [`results/releases/submission.telemetry.json`](results/releases/submission.telemetry.json) | `dc0fcdb200da` | `711,046` | Canonical `400`-target telemetry, `7` patches, and 4-way certification. |
| `git_tracked` | `build_submission` | [`results/releases/submission.zip`](results/releases/submission.zip) | `730f804fb3f5` | `11,903,553` | Final `400`-target certified submission archive (also mirrored on GitHub Releases). |
| `release_asset` | `assemble_base` | `results/releases/base_assembly.zip` | `2eeebd3e9144` | `11,904,652` | Stage-08 `400`-target base assembly (`CORE v2.2` + Hybrid cascade). |
| `generated_on_demand` | `apply_hygiene_rules` | `results/releases/hygiene_stage/hygiene_rules_ab.zip` | — | — | Intermediate Stage-08 hygiene Rules `(a)+(b)` archive. |
| `generated_on_demand` | `apply_hygiene_rules` | `results/releases/hygiene_stage/hygiene_rules_ab_summary.json` | — | — | Stage-08 hygiene Rules `(a)+(b)` diagnostic & Batch-0 summary. |

### Stage 09 — Independent Certification and Provenance Audits

**Rules:** [`workflow/rules/09_verification.smk`](workflow/rules/09_verification.smk) · **Docs:** [`stages/09_verification/README.md`](stages/09_verification/README.md) · **Manifest Entries:** `3` (`2 git_tracked`, `1 generated_on_demand`)

| Class | Rule | Path | SHA-256 (12) | Bytes | Description |
|---|---|---|---:|---:|---|
| `git_tracked` | `manual_release_record` | [`results/audit/MODEL_PROVENANCE.json`](results/audit/MODEL_PROVENANCE.json) | `f5ec28dd840c` | `13,390` | Master provenance pinning weights, MSAs, [`provsnap`](https://github.com/scienting/provsnap) locks, and archives. |
| `git_tracked` | `manual_release_record` | [`results/audit/submission_leaderboard.json`](results/audit/submission_leaderboard.json) | `1a1f4f5c6463` | `2,985` | Final Blind-400 standings (`72.50%`, `290/400`, rank `18/51`, `#5` `LDDT-LP`, full continuous means), live public-200 (`S10` `73.0%` + `S5` `71.5%`), and implied hidden-200 metrics. |
| `generated_on_demand` | `verification_gate` | `logs/09_verification_passed.ok` | — | — | Stage-09 archive certification, `pytest`, and static checks sentinel. |

Under `inclusion_policy`, Git also tracks [`results/SUBMISSION_CERTIFICATION.md`](results/SUBMISSION_CERTIFICATION.md) and [`results/audit/checkpoint_manifest.json`](results/audit/checkpoint_manifest.json) outside the manifest (`*.md` and self-reference exclusions).

### Stage 10 (Opt-In) — Falsification and Receptor-State Prior Audits

**Rules:** [`workflow/rules/10_audits.smk`](workflow/rules/10_audits.smk) · **Docs:** [`stages/10_audits/README.md`](stages/10_audits/README.md) · **Manifest Entries:** `25` (`20 git_tracked`, `5 generated_on_demand`)

| Class | Rule | Path | SHA-256 (12) | Bytes | Description |
|---|---|---|---:|---:|---|
| `git_tracked` | `run_stage0_gate_audit` | [`results/audit/stage0_verdict.json`](results/audit/stage0_verdict.json) | `dec52d0ee3f3` | `4,751` | Opt-in `GATE-001` Stage-0 verdict (`KILL_BOTH_HOLD_S10`). |
| `git_tracked` | `run_pocket_prior_audit` | [`results/audit/pocket_prior_summary.json`](results/audit/pocket_prior_summary.json) | `a77616e0aeb9` | `1,033` | Pre-cutoff soft `Tyr161`/`Asp129` prior CV and Blind-400 summary. |
| `git_tracked` | `run_pocket_prior_audit` | [`results/audit/blind400_pocket_prior.parquet`](results/audit/blind400_pocket_prior.parquet) | `32df67424037` | `29,961` | Per-target soft `Tyr161`/`Asp129` posteriors (`400` targets). |
| `git_tracked` | `extract_gnina_vina_loso_diagnostics` | [`results/audit/bench142_gnina_oof_report.json`](results/audit/bench142_gnina_oof_report.json) | `bca59b1457c3` | `3,027` | Post-hoc CPU GNINA+Vina strict Murcko OOF validation (`ZIKV-Bench-142`, `AUROC 0.902`). |
| `git_tracked` | `run_prospective_risk_triage_audit` | [`results/audit/blind400_prospective_risk_triage.csv`](results/audit/blind400_prospective_risk_triage.csv) | `4919c89eb835` | `156,741` | Pre-registered zero-leaderboard Blind-400 prospective failure-risk triage (`400` targets). |
| `git_tracked` | `run_prospective_risk_triage_audit` | [`results/audit/blind400_prospective_risk_manifest.json`](results/audit/blind400_prospective_risk_manifest.json) | `1169991c727b` | `14,325` | Cryptographic pre-registration manifest for Blind-400 prospective risk triage (`0` leaderboard reads). |
| `git_tracked` | `run_postmortem_analysis` | [`results/audit/track1_physics_trunk_posebusters.json`](results/audit/track1_physics_trunk_posebusters.json) | `5c8289a8dd13` | `51,987` | Coordinate-free PoseBusters `v0.6.5` (`redock`, `27` checks) `400/400` audit ledger for frozen `track1_physics_trunk.zip` (`S5`). |
| `git_tracked` | `run_postmortem_analysis` | [`results/audit/cofold_pool_posebusters.json`](results/audit/cofold_pool_posebusters.json) | `68ae52b8fd07` | `1,274,546` | Coordinate-free PoseBusters `v0.6.5` (`redock`, `27` checks) `5,560`-pose audit ledger over all `278` unlocked dual-engine raw co-fold CIFs (`4,656/5,560` pass). |
| `git_tracked` | `run_postmortem_analysis` | [`data/processed/postmortem_per_target.parquet`](data/processed/postmortem_per_target.parquet) | `2cd2a14a862d` | `266,401` | Post-mortem `400`-target evaluation, error decomposition, stereo audit, risk/PI residuals, and failure taxonomy. |
| `git_tracked` | `run_postmortem_analysis` | [`data/processed/postmortem_unblinded_crystals.parquet`](data/processed/postmortem_unblinded_crystals.parquet) | `2dda7f936000` | `84,828` | Coordinate-free crystallographic metadata, symmetry-mate contacts, bridging waters, and `7H2O`-frame pocket plasticity (`400` crystals). |
| `git_tracked` | `run_postmortem_analysis` | [`data/processed/postmortem_confidence_calibration.parquet`](data/processed/postmortem_confidence_calibration.parquet) | `4c2b1d3beaa0` | `25,837` | Discrimination, calibration, Brier/BSS, ECE, and Murcko-bootstrap CIs across thresholds (`1.5 Å` & `2.0 Å`), strata, and predictors. |
| `git_tracked` | `run_postmortem_analysis` | [`data/processed/postmortem_risk_coverage.parquet`](data/processed/postmortem_risk_coverage.parquet) | `4a30ddfd756c` | `13,063` | Selective-prediction risk-coverage curves, discrete `AURC`, and excess `E-AURC` across confidence predictors. |
| `git_tracked` | `run_postmortem_analysis` | [`data/processed/postmortem_stratified_breakdown.parquet`](data/processed/postmortem_stratified_breakdown.parquet) | `6858c2c78bbc` | `16,560` | Multi-dimensional accuracy, geometry, and calibration breakdown across tracks, engines, policies, chemistry, and crystal confounders. |
| `git_tracked` | `run_postmortem_analysis` | [`data/processed/postmortem_leaderboard.parquet`](data/processed/postmortem_leaderboard.parquet) | `22786853e50a` | `21,191` | Cleaned `56`-entry final Blind-400 leaderboard with explicit SE columns, continuous-metric ranks, and CLD equivalence. |
| `git_tracked` | `run_postmortem_analysis` | [`data/processed/postmortem_physics_vs_cofold.parquet`](data/processed/postmortem_physics_vs_cofold.parquet) | `5776dd8803b2` | `135,957` | Paired `400`-target pure-physics (`S5`, `400/400` `PB-27` verified) vs. hybrid co-folding (`S10`) counterfactual table with pose-to-pose RMSD, induced-fit deltas, and 2×2 McNemar outcomes. |
| `git_tracked` | `run_postmortem_analysis` | [`data/processed/postmortem_cofold_pool_oracle.parquet`](data/processed/postmortem_cofold_pool_oracle.parquet) | `36e788dc37d7` | `402,801` | Coordinate-free `5,560`-pose raw dual-engine co-fold pool OST-parity + `PB-27` table (`278` unlocked targets × `20` poses) supporting oracle ceilings, ranking baselines, and causal Stage-08 soak/chiral-rebuild audits. |
| `git_tracked` | `run_postmortem_analysis` | [`data/processed/postmortem_surgical_patches.parquet`](data/processed/postmortem_surgical_patches.parquet) | `83349bb88d2e` | `10,632` | Exact before/after post-mortem evaluation of the `7` Stage-08 surgical refinements (`base_assembly.zip` + verified `base_assembly.telemetry.json` vs. `submission.zip`, `393/393` unchanged PDBs byte-identical). |
| `git_tracked` | `run_postmortem_analysis` | [`data/processed/postmortem_a5_merges.parquet`](data/processed/postmortem_a5_merges.parquet) | `1f4c87b3aca5` | `19,558` | Post-mortem oracle evaluation of all `81` hygiene-passing `A5` two-fragment merge SDFs scored against unblinded crystals, `S5`, and `S10`. |
| `git_tracked` | `run_postmortem_analysis` | [`data/processed/postmortem_interaction_recovery.parquet`](data/processed/postmortem_interaction_recovery.parquet) | `d3abc2b43b96` | `84,684` | Native-frame 3D interaction, key ZIKV pharmacophore, and buried-SASA recovery table comparing `S5` and `S10` against all `400` unblinded crystals. |
| `git_tracked` | `run_postmortem_analysis` | [`results/audit/postmortem_summary.json`](results/audit/postmortem_summary.json) | `6679046737f4` | `214,815` | Post-mortem master audit ledger pinning cryptographic anchors (incl. unblinded corpus, `PB-27` ledgers, `base_assembly.zip` + telemetry, and `6` co-fold tarballs), official parity, calibration, `S5`-vs-`S10`, pool oracle, `+7` patches, `A5` merges, interaction recovery, and leaderboard summary. |
| `generated_on_demand` | `run_stage0_gate_audit` | `results/releases/S8.zip` | — | — | Optional Submission-8 baseline archive for Stage-10 `GATE-001` (unused in replay). |
| `generated_on_demand` | `run_stage0_gate_audit` | `data/validation/unseen17/**` | — | — | Optional post-cutoff `unseen17` validation cache for Stage-10 `GATE-001`. |
| `generated_on_demand` | `extract_gnina_vina_loso_diagnostics` | `results/audit/risk_triage_cache/**` | — | — | Intermediate post-hoc GNINA+Vina feature Parquets, JSONL resume caches, and `5,520`-CIF Track-2 LOSO cache. |
| `generated_on_demand` | `run_postmortem_analysis` | `data/raw/structure-dataset-unblinded/**` | — | — | Externally supplied local gitignored `400`-crystal unblinded experimental XChem `P4_3 2 2` reference PDBs (read-only post-mortem input; never committed and not regenerated by `mode=full_gpu`). |
| `generated_on_demand` | `run_postmortem_analysis` | `data/raw/structure_leaderboard*.csv` | — | — | Externally supplied local gitignored full `56`-entry Blind-400 leaderboard CSV (read-only post-mortem input; never committed and not regenerated by `mode=full_gpu`). |

## Verification and Regeneration Commands

Run the offline checkpoint verifier anytime without containers or network access.
Pass `-F` (`--forceall`) when regenerating tracked Stage 02–05 or Stage 10 targets on a fresh clone so Snakemake does not skip existing files.

```bash
# 1. Verify all 479 manifest entries (449 git_tracked digests/sizes, .gitignore hygiene, and 7 release_asset specs):
pixi run -e dev python scripts/build_checkpoint_manifest.py --check

# 2. Verify downloaded Stage-06 Track-1 trunk and Stage-07 6-chunk co-fold digests via Snakemake:
pixi run -e dev snakemake --cores 1 logs/06_physics_trunk_verified.ok logs/07_cofold_chunks_verified.ok

# 3. Verify active v2 provenance, license policy, and results/ hygiene
# (add --strict when data/raw/ is absent or synced to current data/manifests/*.lock):
pixi run -e dev python scripts/verify_provenance.py --scope v2-active --no-write

# 4. Regenerate Stage-08 replay checkpoints (base_assembly.zip, hygiene_stage/*, submission.zip):
pixi run -e dev snakemake --cores 12 results/releases/submission.zip

# 5. Regenerate Stage-01..05 checkpoints on a fresh clone (--use-singularity supplies OpenMM in physics_soak.sif):
pixi run -e dev snakemake -F --cores 4 --use-singularity --singularity-args "--bind $PWD" \
  logs/01_provenance_verified.ok \
  results/audit/crystallographic_stats.json \
  data/holo_library/zicpro_mscs_hotspots.json \
  data/holo_library/receptors_soak_ph48/7H2O.pdb \
  --config mode=full_gpu
```
