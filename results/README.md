# Results Directory Guide

This directory holds machine-readable audit ledgers, co-folding chunk metadata, `A5` two-fragment tie-breakers, final submission telemetry, and the human-readable certification record for Stages `02` and `06`–`10`.
[`audit/checkpoint_manifest.json`](audit/checkpoint_manifest.json) indexes `155` tracked data and audit files under `results/` (excluding `.gitkeep`, `*.md`, and the manifest itself) alongside all `7` external companion release archives (`479` checkpoints across `data/` and `results/`).
See [`CHECKPOINTS.md`](../CHECKPOINTS.md) for the exact SHA-256 and byte-size ledger, [`data/README.md`](../data/README.md) for upstream inputs, and [`WALKTHROUGH.md`](../WALKTHROUGH.md) for reproduction commands.

## Directory Map

Counts below exclude `.gitkeep` placeholders:

| Path | Stage(s) | Storage Class | Contents |
|---|---|---|---|
| [`SUBMISSION_CERTIFICATION.md`](SUBMISSION_CERTIFICATION.md) | `08`, `09` | Tracked (doc) | Human-readable certification (`72.50%` / `290/400` final Blind-400, `73.0%` / `146/200` live public-200, `400/400` PoseBusters `v0.6.5`, and Stage-08 `+7` refinement audit). |
| [`audit/`](audit/) | `02`, `09`, `10` | Tracked (`13`) + on-demand | Master provenance, checkpoint manifest, crystallographic stats, final Blind-400 and live public-200 leaderboard record, `S5` and `5,560`-pose co-fold pool PoseBusters audit ledgers, Stage-10 opt-in audit and post-mortem outputs, and gitignored `risk_triage_cache/`. |
| [`cofold_chunks/`](cofold_chunks/) | `07` | Tracked (`55`) + release (`6`) + on-demand | Immutable `SHA256SUMS.txt`, per-chunk metadata across `ob1_stage2_chunk0{0..5}_analysis/`, target paths for `6` raw co-fold tarballs (`5,560` CIFs), and optional Colab PDB/log exports. |
| [`poses/`](poses/) | `07` | Tracked (`83`) | `81` `A5` crystallographic two-fragment tie-breaker SDFs plus manifest under [`a5_merges_blind400/`](poses/a5_merges_blind400/) and post-cutoff [`batch0_cofold_validation.json`](poses/batch0_cofold_validation.json). |
| [`releases/`](releases/) | `06`, `08`, `10` | Tracked (`4`) + release (`1`) + on-demand | Tracked [`submission.zip`](releases/submission.zip), [`track1_physics_trunk.zip`](releases/track1_physics_trunk.zip), [`submission.telemetry.json`](releases/submission.telemetry.json), and [`base_assembly.telemetry.json`](releases/base_assembly.telemetry.json), target path for `base_assembly.zip`, replay intermediates, and optional Stage-10 `S8.zip`. |
| [`molstar/`](molstar/) | `02` | Tracked (`1`) + on-demand | Tracked [`channels/solvent_channels_summary.json`](molstar/channels/solvent_channels_summary.json) plus on-demand Mol\* (`.mvsx`) scenes and trimmed `2Fo-Fc` CCP4 maps (`~19 MB`). |

## Key Entry Points by Subfolder

Downstream reports, figure pipelines, and replay jobs read these ledgers directly.
Exact SHA-256 digests and byte sizes live in [`CHECKPOINTS.md`](../CHECKPOINTS.md) and [`audit/checkpoint_manifest.json`](audit/checkpoint_manifest.json).

- **Provenance and manifest ([`audit/`](audit/), Stages `02`, `09`):** [`MODEL_PROVENANCE.json`](audit/MODEL_PROVENANCE.json) pins [`provsnap`](https://github.com/scienting/provsnap) locks (`955/955`), offline `195-aa` MSA digests, public weights (`Protenix-v1`, `OpenBind-0`), and release archives.
  [`checkpoint_manifest.json`](audit/checkpoint_manifest.json) tracks all `479` checkpoints (`449` `git_tracked`, `7` `release_asset`, `23` `generated_on_demand`) via [`scripts/build_checkpoint_manifest.py`](../scripts/build_checkpoint_manifest.py).
- **Structure and leaderboard snapshots ([`audit/`](audit/), Stages `02`, `09`):** [`crystallographic_stats.json`](audit/crystallographic_stats.json) pairs with the `15` Stage-02 Parquets in [`data/processed/`](../data/processed/).
  [`submission_leaderboard.json`](audit/submission_leaderboard.json) records the final Blind-400 standings (`72.50%`, `290/400`, rank `18/51`, `#5` `LDDT-LP`, Tier 4, mean `BiSyRMSD = 1.6013 Å`, `lDDT-PLI = 0.8551`, `LDDT-LP = 0.9800`) alongside live Public-200 (`73.0%`) and exact implied Hidden-200 metrics (`72.0%`, `BiSyRMSD = 1.6739 Å`).
- **Opt-in Stage-10 diagnostics ([`audit/`](audit/), Stage `10`):** [`stage0_verdict.json`](audit/stage0_verdict.json) records `GATE-001` (`KILL_BOTH_HOLD_S10`), while [`pocket_prior_summary.json`](audit/pocket_prior_summary.json) and [`blind400_pocket_prior.parquet`](audit/blind400_pocket_prior.parquet) hold the `Tyr161`/`Asp129` prior CV and Blind-400 posteriors.
  [`bench142_gnina_oof_report.json`](audit/bench142_gnina_oof_report.json), [`blind400_prospective_risk_triage.csv`](audit/blind400_prospective_risk_triage.csv), and [`blind400_prospective_risk_manifest.json`](audit/blind400_prospective_risk_manifest.json) capture post-hoc zero-leaderboard risk triage (`AUROC 0.902` on `ZIKV-Bench-142`, GNINA+Vina + `5,520`-CIF Track-2 LOSO).
  [`postmortem_summary.json`](audit/postmortem_summary.json), [`track1_physics_trunk_posebusters.json`](audit/track1_physics_trunk_posebusters.json) (`400/400` `PB-27` on `S5`), and [`cofold_pool_posebusters.json`](audit/cofold_pool_posebusters.json) (`4,656/5,560` `PB-27` on raw co-fold CIFs) pair with the `11` `data/processed/postmortem_*.parquet` tables to record unblinded OST-parity scoring (`290/400`), paired pure-physics `S5` vs. hybrid `S10` counterfactuals (`268 -> 290`, `+22` hits, McNemar `p = 0.0054`, `S5` Rank `25/56`, oracle `308/400` at Rank `8/56`), the PB-27-certified `5,560`-pose co-fold pool oracle (`217/276` official PB-27, `+17` Stage-08 rescues / `0` regressions: `+14/19` chiral rebuild, `+2` PB-27 / `0` geom on `68` non-rebuilt `E2` soaked), exact `+7` surgical patches (`292 -> 290`), `81` `A5` merges (`32/81`, `0` rescues over `S10`), native pH 4.8 3D interaction recovery (`PLIF` F1 `0.784 -> 0.817`), prospective confidence calibration (`AUROC = 0.840` at `2.0 Å`, `0.938` on Track-1), pocket-prior validation (`Tyr161 AUROC = 0.849`), failure taxonomy, and full `56`-entry leaderboard analytics.
  Intermediate caches sit under gitignored `audit/risk_triage_cache/`.
- **Dual-engine co-folding ([`cofold_chunks/`](cofold_chunks/), [Stage 07](../stages/07_cofolding/README.md)):** [`SHA256SUMS.txt`](cofold_chunks/SHA256SUMS.txt) pins `24` files (`6` raw `.tar.gz` archives plus `18` chunk JSONs). Each `ob1_stage2_chunk0{0..5}_analysis/` folder tracks `9` metadata files and accepts its companion `*_raw_cofold_outputs.tar.gz` tarball (`~257 MB` total) for CPU replay. Folder names keep the historical `ob1_stage2_chunk0*` Colab prefix so tarball digests match `SHA256SUMS.txt` without re-packing. Stage 08 ignores optional Colab PDB and log exports.
- **Tie-breakers and Batch-0 validation ([`poses/`](poses/), Stage `07`):** [`a5_merges_blind400/`](poses/a5_merges_blind400/) stores [`a5_merges_blind400_manifest.json`](poses/a5_merges_blind400/a5_merges_blind400_manifest.json) and `81` `*_a5.sdf` crystallographic two-fragment merge candidates. [`batch0_cofold_validation.json`](poses/batch0_cofold_validation.json) archives post-cutoff validation across `5` `P4_3 2 2` crystals for [`scripts/apply_hygiene_rules.py`](../scripts/apply_hygiene_rules.py).
- **Release archives and telemetry ([`releases/`](releases/), [Stages 06 & 08](../stages/08_assembly/README.md)):** Git tracks final [`submission.zip`](releases/submission.zip) and frozen Track-1 [`track1_physics_trunk.zip`](releases/track1_physics_trunk.zip) alongside [`submission.telemetry.json`](releases/submission.telemetry.json) (per-target provenance, receptor policies, `7` refinements, 4-way certification) and [`base_assembly.telemetry.json`](releases/base_assembly.telemetry.json).
  One external gitignored `release_asset` ZIP (`base_assembly.zip`) anchors pre-hardening Stage-08 replay; [`config/workflow.yaml`](../config/workflow.yaml) pins all three ZIP hashes.
  On-demand outputs here include `hygiene_stage/`, `mode=full_gpu` `track1_physics_trunk.telemetry.json`, and optional Stage-10 `S8.zip`.
- **Interactive Mol\* scenes ([`molstar/`](molstar/), [Stage 02](../stages/02_structure_analysis/README.md)):** Git tracks [`channels/solvent_channels_summary.json`](molstar/channels/solvent_channels_summary.json) (`7H2O` `P4_3 2 2` percolation metrics). Four on-demand Stage-02 exporters write `01`–`09` ensemble and pocket `.mvsx` scenes, `density/` trimmed `2Fo-Fc` CCP4 maps, and `channels/10_p4322_solvent_channels.mvsx` (`~19 MB` total) under [`config/molstar_style.yaml`](../config/molstar_style.yaml).

## Licensing

Per [`REUSE.toml`](../REUSE.toml) and [`LICENSE-DATA`](../LICENSE-DATA), tracked artifacts and documentation under `results/**` carry a [`CC-BY-4.0`](https://creativecommons.org/licenses/by/4.0/) license (`2026 Scienting`).

## Verification

```bash
# Verify checkpoint manifest parity and tracked SHA-256 digests:
pixi run -e dev python scripts/build_checkpoint_manifest.py --check

# Verify active v2 provenance and results/ hygiene
# (add --strict when data/raw/ is absent or synced to current data/manifests/*.lock):
pixi run -e dev python scripts/verify_provenance.py --scope v2-active --no-write

# Certify tracked results/releases/submission.zip live against PoseBusters v0.6.5 and all structural gates:
pixi run -e dev scienting-openbind1 verify --posebusters results/releases/submission.zip
```
