# Stage 10 (Opt-In) — Falsification, Receptor-State Prior, Risk-Triage, and Post-Mortem Audits

Stage 10 holds four declarative diagnostic audits disabled by default in [`config/workflow.yaml`](../../config/workflow.yaml) under `opt_in_audits`.
Keeping them opt-in preserves `100%` byte-identical canonical `mode="replay"` submission reproduction.

## Opt-In Audits and Recorded Empirical Verdicts

### 1. `GATE-001` Stage-0 Falsification Audit (`scripts/run_stage0_gate.py`)

This audit tests whether surgical existing-pool swaps (`HYP-005`) or analytical `H_phys` plus MCS-tethered `MMFF94s` rescoring (`HYP-001`) can improve `results/releases/submission.zip` without regressions. Rules and thresholds live in [`config/stage0_gate.yaml`](../../config/stage0_gate.yaml).

The live run audited `10` inputs—`submission.zip`, `S8.zip`, `6` co-fold chunk tarballs, `s1_holo_catalog.csv`, and `p4322_symmetry_wall.pdb`—alongside `149` pre-cutoff `P4_3 2 2` crystals and `17` post-`2025-06-30` unseen crystals. All `10` inputs passed existence and CRC checks, matching `7/10` pinned SHA-256 digests; the remaining `3/10` carried no pinned expected hash. The verdict in [`results/audit/stage0_verdict.json`](../../results/audit/stage0_verdict.json) routes to **`KILL_BOTH_HOLD_S10`**. It records `0` unvalidated edits (`hyp005_unvalidated_hpd_geom_edit_count: 0`), failed Go predicate `holo154_hpd_geom_native_fpr <= 0.02`, and triggered Kill predicate `both_contenders_failed_or_uncalibrated >= 1`.

**Fail-closed CLI behavior.** `scripts/run_stage0_gate.py` refuses a positive verdict unless you supply an empirical metrics file via `--metrics-json`. Without that flag, Snakemake's `run_stage0_gate_audit` records `empirical_metrics_loaded: false`. Pass `--candidate-zip` to verify pairwise locked-124 SHA-256 immutability against `submission.zip`; omitting `--candidate-zip` checks member presence inside the baseline archive. Under the hood, `stage0_audit/resonance.py` shares `_resonance_core.py` for atom-order canonicalization, fail-closed tautomer enumeration, and cleared 3D chiral tags.

### 2. Soft `Tyr161`/`Asp129` Receptor-State Prior Audit (`scripts/run_pocket_prior_audit.py`)

This audit fits a leave-one-scaffold-out Nadaraya–Watson kernel across `149` pre-cutoff `P4_3 2 2` holo crystals covering `114` Bemis–Murcko scaffolds. Quadrant Brier error drops `25.2%` below the base-rate null. On post-cutoff `unseen17`, modal accuracy reaches `16/17` (`94.1%`), split into `4/5` (`80.0%`) on `P4_3 2 2` and `12/12` (`100%`) on `P4_3 2_1 2`. Note that `P4_3 2_1 2` ligands sit far from training scaffolds: `max(N_eff) = 0.307`, and `5/12` have `N_eff = 0.0`, so those `12` calls default to the `compact_t` base rate.

Snakemake's `run_pocket_prior_audit` passes `--submission-zip` automatically and audits all `400` targets (`n_audited: 400`). Archived outputs in [`results/audit/pocket_prior_summary.json`](../../results/audit/pocket_prior_summary.json) and [`results/audit/blind400_pocket_prior.parquet`](../../results/audit/blind400_pocket_prior.parquet) report **`0/400` high-confidence discrepancies** under the default gate: `N_eff >= 3.0`, `P(obs) < 0.15`, and `P(modal) >= 0.75`.

One caveat matters here. Across Blind-400, `max P(modal) = 0.656 < 0.75`, so the default `P(modal)` floor never triggers. Dropping that floor leaves `117` targets with `N_eff >= 3.0`: `87` match the modal quadrant and `30` differ. Only `5/117` carry `P(obs) < 0.15`—`blind_challenge_205`, `253`, `273`, `376`, and `382`—all observed as `expanded_g-` against modal `expanded_t` at `P(obs) = 0.061–0.090`.

### 3. Post-Hoc Prospective Failure-Risk Triage Audit (`scripts/extract_gnina_loso_diagnostics.py`, `scripts/run_prospective_risk_triage.py`)

This audit runs strictly **after** Stage-09 certification (`logs/09_verification_passed.ok`). GNINA `v1.3.3` (`--cnn fast --no_gpu`) and AutoDock Vina never entered pose generation, consensus selection, or assembly. Both CLI drivers install `ZeroLeaderboardTracker` via `sys.addaudithook`, guaranteeing `leaderboard_file_accessed: 0`. Calibration uses `ZIKV-Bench-142` (`142/142` strict exact+generic Bemis–Murcko scaffold OOF CV) plus OST-parity leave-one-seed-out (LOSO) star graphs across all `5,520` raw Track-2 CIFs.

Mind the failure threshold. Risk triage defines failure at **`BiSyRMSD >= 2.0 Å` or `lDDT-PLI <= 0.80`** in `src/scienting/openbind1/risk_triage/types.py`. That cutoff is looser than the official `< 1.5 Å` public-leaderboard criterion, where the submission passes `73.0%`.

- **Bench-142 OOF validation ([`results/audit/bench142_gnina_oof_report.json`](../../results/audit/bench142_gnina_oof_report.json)):** A `14`-feature monotone GLM achieves `AUROC = 0.902` (`1,000`-permutation `p < 0.001`, null `0.500`), `BSS = 0.418`, and `ECE = 0.056`. This label-permutation test shuffles outcomes against fixed out-of-fold probabilities without refitting the GLM per replicate, yielding `(0 + 1) / (1,000 + 1) = 0.000999` under Phipson and Smyth (2010); the SHA-256-locked archived JSON retains `"combined_perm_p_value": 0.0` from the pre-fix `b / B` estimator, while `bench142_extractor.py` now computes `(b + 1) / (B + 1)`. Rank correlations reach `rho_BiSy = 0.649`, `rho_PLI = 0.727`, and `rho_LP = 0.498`. Nested `90%` split-conformal prediction interval (`90% PI`) coverage on `ZIKV-Bench-142` hits `93.0%` (`BiSy`) and `92.3%` (`PLI`).
- **Blind-400 triage ([`results/audit/blind400_prospective_risk_triage.csv`](../../results/audit/blind400_prospective_risk_triage.csv), [`results/audit/blind400_prospective_risk_manifest.json`](../../results/audit/blind400_prospective_risk_manifest.json)):** At the `2.0 Å` threshold, expected pass rate is `84.8%` (`339.3/400`): `91.1%` Track-1 (`124/400`) and `82.0%` Track-2 (`276/400`). Targets split into `217` `Leave Alone / Safe`, `97` `Inspect / Borderline`, and `86` `High-Risk Focus`. Track-2 LOSO dispersion flags `89` engine splits, and post-hoc GNINA disagreement flags `31` shared co-fold blind spots (`p_ens_loso <= 0.15` with `GNINA_DISAGREE_FLAG`).
- **Interval semantics, coverage shift, and frozen Stage-10 caveats:** Per-target `BiSyRMSD` and `lDDT-PLI` bounds are **90% prediction intervals (`90% PI`)** for individual target realizations rather than `90%` confidence intervals (`90% CI`), and Track 1 and Track 2 construct them differently. Track 1 (`124/400`) applies `ZIKV-Bench-142` split-conformal log-space PIs (`q90_logr = 0.5916`), whereas Track 2 (`276/400`) runs a 2-level Dirichlet LOSO bootstrap over the `19` non-winning raw co-fold poses shifted by a deterministic zero-variance scalar `dr_exc` (`triage_runner.py`). Finite-sample conformal coverage guarantees do not transfer to Blind-400 under covariate shift (`64.1%` leads in `ZIKV-Bench-142` vs. `83.25%` in Blind-400 and `85.5%` in Track 1) or pipeline shift (bare 3D-invariant MCS template poses on `ZIKV-Bench-142` vs. `GFN2-xTB+ALPB` refinement in Track 1 and dual-engine co-folding in Track 2). Two frozen artifacts remain disclosed verbatim in the SHA-256-locked triage CSV: (i) chiral-rebuilt Track-2 winners (`blind_challenge_186`, `211`, `287`) were scored against un-rebuilt raw CIFs in the inverted enantiomer, artificially inflating `p_ens_loso` and compressing LOSO spread while deterministic `dr_exc` adds zero width (yielding Rank-1 `blind_challenge_186`'s `[3.36, 3.78] Å` band despite strong post-repair consensus); and (ii) two single-outlier Track-2 rows (`blind_challenge_108`: `0.79 Å [0.11, 0.63]`; `blind_challenge_371`: `1.16 Å [0.38, 0.94]`) have empirical point means (`BiSyRMSD_hat`) strictly above their 95th bootstrap quantile (`hat > hi90`).
- **Reproduction prerequisites:** Running `extract_gnina_vina_loso_diagnostics` from scratch uses the isolated `gnina-audit` Pixi environment configured in [`pixi.toml`](../../pixi.toml).
  It also requires `logs/09_verification_passed.ok`, Stage-06/07/08 companion release archives, and all `154` standardized Stage-03 receptor PDBs under `data/holo_library/receptors_154/*.pdb` (built under `mode=full_gpu`).

### 4. Unblinded Post-Mortem Confidence, Crystal, and Leaderboard Audit (`scripts/run_postmortem_analysis.py`)

This opt-in audit evaluates the frozen certified archive ([`results/releases/submission.zip`](../../results/releases/submission.zip)), the frozen Track-1 pure-physics trunk ([`results/releases/track1_physics_trunk.zip`](../../results/releases/track1_physics_trunk.zip)), and pre-registered risk triage ([`results/audit/blind400_prospective_risk_triage.csv`](../../results/audit/blind400_prospective_risk_triage.csv)) against the locally staged, gitignored unblinded `400`-crystal dataset (`data/raw/structure-dataset-unblinded/`) and full `56`-entry leaderboard (`data/raw/structure_leaderboard_rpahli8m.csv`).
At runtime it cryptographically verifies the SHA-256 digests of the frozen inputs (`submission.zip`, `track1_physics_trunk.zip`, `track1_physics_trunk_posebusters.json`, and `blind400_prospective_risk_triage.csv`), pins a deterministic SHA-256 corpus digest over the `400` unblinded crystal PDBs, runs in pure NumPy/Polars/Gemmi/RDKit (zero `scipy` dependency), and stores seven coordinate-free derived Parquet tables under `data/processed/postmortem_*.parquet` alongside [`results/audit/postmortem_summary.json`](../../results/audit/postmortem_summary.json).

- **Exact official leaderboard parity and stereochemical audit:** Six of the `400` unblinded crystal structures (`blind_challenge_017`, `019`, `020`, `158`, `263`, `337`) refine a different stereoisomer (`4` chiral inversions, `2` `1,4`-cyclohexane *cis*/*trans* inversions) than the official blinded input SMILES.
  Applying OpenStructure-aligned non-chiral graph matching on those six targets matches the official `scient.ing` leaderboard counts identically (`290/400` composite successes, `292/400` `BiSyRMSD < 1.5 Å`, `314/400` `lDDT-PLI > 0.80`) and continuous means within `Δ BiSyRMSD = +0.0020 Å`, `Δ lDDT-PLI = +3.7 × 10⁻⁶`, and `Δ LDDT-LP = -9.7 × 10⁻⁷`.
- **Prospective confidence calibration:** At the pre-registered `2.0 Å` / `lDDT-PLI > 0.80` triage cutoff (`77.75%`, `311/400` observed vs. `84.84%` expected, `-7.09 pp` calibration gap), `P_hat_fail` reaches `AUROC = 0.840` (Murcko-clustered 95% CI `[0.782, 0.887]`, Phipson–Smyth `p < 0.001`), `BSS = 0.291`, and `ECE = 0.075` (`AUROC = 0.784` at official `1.5 Å`).
  Track-1 (`n = 124`, `87.10%` official / `90.32%` at `2.0 Å`) achieves `AUROC = 0.938`, `BSS = 0.482`, `ECE = 0.046`, and a `-0.77 pp` calibration gap, whereas Track-2 (`n = 276`, `65.94%` official / `72.10%` at `2.0 Å`: `OpenFold3` `78.79%` vs. `Protenix-v1` `58.76%`) carries almost the entire optimistic bias (`-9.92 pp`) and `90% PI` undercoverage (`65.2%` `BiSyRMSD`, `62.7%` `lDDT-PLI` vs. Track-1's `80.6%` / `96.0%`).
  Triage tiers stratify failure rates monotonically (`Leave Alone / Safe` `8.8%` -> `Inspect / Borderline` `20.6%` -> `High-Risk Focus` `58.1%` at `2.0 Å`, Cochran–Armitage `Z = 8.97, p = 3.1 × 10⁻¹⁹`), `ENGINE_SPLIT_FLAG` carries `OR = 7.17` (`p = 1.8 × 10⁻¹³`), and `CHIRAL_REBUILT_WINNER_FLAG` shows zero elevated failure rate (`26.3%` vs. `22.0%`, `OR = 1.26`, `p = 0.585` at `2.0 Å`; `26.3%` vs. `27.6%`, `p = 1.0` at official `1.5 Å`).
- **Pocket-prior and crystal validation:** All `400/400` unblinded structures sit in `P4_3 2 2` (median `1.82 Å`, `R_free = 0.2787`, `140` with modeled DMSO, `59` within `4.0 Å` of a crystal symmetry mate).
  Prospective `pocket_prior` quadrant Brier error (`0.581`) beats both the training-set null (`0.741`, `-21.6%`) and empirical null (`0.701`, `-17.2%`), reaching `Tyr161` `AUROC = 0.849`, `Asp129` `AUROC = 0.747`, and `74.4%` (`87/117`) modal accuracy at `N_eff >= 3.0`.
- **Full Blind-400 leaderboard standing:** Across all `56` final entries (`51` eligible participants), `scient.ing` finishes Rank `18/51`, `#5` in pocket geometry (`LDDT-LP = 0.9800`), `#14` in `lDDT-PLI`, and statistically tied (`CLD = g,h,i,j`) across ranks `9–25`.
- **Paired pure-physics (`S5`) vs. hybrid co-folding (`S10`) counterfactual:** Scoring [`results/releases/track1_physics_trunk.zip`](../../results/releases/track1_physics_trunk.zip) across all `400` unblinded crystals with full `400/400` PoseBusters `v0.6.5` (`PB-27`) certification ([`results/audit/track1_physics_trunk_posebusters.json`](../../results/audit/track1_physics_trunk_posebusters.json)) yields `268/400` (`67.00%`, Rank `25/56` excluding `scient.ing`, `+6.75 pp` over `baseline-OpenBind-0`), establishing a statistically significant **`+22`-complex (`+5.50 pp`, Murcko-clustered 95% CI `[+2.15, +10.24] pp`)** co-folding lift (`40` rescued vs. `18` regressed, exact two-sided McNemar `p = 0.0054`, `ΔBiSyRMSD = -0.291 Å`, `ΔlDDT-PLI = +0.0405`, `ΔLDDT-LP = +0.0035`).
  Implied Hidden-200 accounts for `+19` of the `+22` net hits (`S5` `62.5%` -> `S10` `72.0%`, `+9.5 pp`), while `100%` of the net gain (`+22/203`, `p = 0.0013`) comes from unsoaked poses (`Policy a` + `Policy b2` raw) versus `0` net hits (`+7/-7`) across `73` vacuum-soaked poses, with an oracle hybrid ceiling of `308/400` (`77.00%`, Rank `8/56` overall).

## Scripts, Checkpoints, and Snakemake Rules

- **Snakemake rules:** [`workflow/rules/10_audits.smk`](../../workflow/rules/10_audits.smk) defines `run_stage0_gate_audit`, `run_pocket_prior_audit`, `extract_gnina_vina_loso_diagnostics`, `run_prospective_risk_triage_audit`, and `run_postmortem_analysis`.
- **Snakemake drivers:** [`scripts/run_stage0_gate.py`](../../scripts/run_stage0_gate.py), [`scripts/run_pocket_prior_audit.py`](../../scripts/run_pocket_prior_audit.py), [`scripts/extract_gnina_loso_diagnostics.py`](../../scripts/extract_gnina_loso_diagnostics.py), [`scripts/run_prospective_risk_triage.py`](../../scripts/run_prospective_risk_triage.py), and [`scripts/run_postmortem_analysis.py`](../../scripts/run_postmortem_analysis.py).
- **Standalone CLIs:** [`scripts/install_gnina_audit_binary.py`](../../scripts/install_gnina_audit_binary.py) and [`scripts/package_and_verify_submission.py`](../../scripts/package_and_verify_submission.py) run outside `10_audits.smk`.
- **Checkpoints (`20` manifest entries):** [`results/audit/stage0_verdict.json`](../../results/audit/stage0_verdict.json), [`results/audit/pocket_prior_summary.json`](../../results/audit/pocket_prior_summary.json), [`results/audit/blind400_pocket_prior.parquet`](../../results/audit/blind400_pocket_prior.parquet), [`results/audit/bench142_gnina_oof_report.json`](../../results/audit/bench142_gnina_oof_report.json), [`results/audit/blind400_prospective_risk_triage.csv`](../../results/audit/blind400_prospective_risk_triage.csv), [`results/audit/blind400_prospective_risk_manifest.json`](../../results/audit/blind400_prospective_risk_manifest.json), [`results/audit/track1_physics_trunk_posebusters.json`](../../results/audit/track1_physics_trunk_posebusters.json), the `7` `data/processed/postmortem_*.parquet` tables, and [`results/audit/postmortem_summary.json`](../../results/audit/postmortem_summary.json), plus non-tracked paths `results/releases/S8.zip`, `data/validation/unseen17/**`, `results/audit/risk_triage_cache/**`, and externally supplied local inputs `data/raw/structure-dataset-unblinded/**` and `data/raw/structure_leaderboard*.csv`.
  Full digests appear in [`CHECKPOINTS.md`](../../CHECKPOINTS.md) and [`results/README.md`](../../results/README.md).

## Reproduction

Because [`results/releases/submission.zip`](../../results/releases/submission.zip) is tracked in Git, `pocket_prior` and `stage0_gate` run directly on a fresh clone. Use Snakemake `-f` rather than `-F` so Snakemake forces only the target audit rule instead of rebuilding Stages 01–09. Complete `pixi run -e dev replay` first so `logs/09_verification_passed.ok` exists before running `gnina-audit`.

```bash
# Run the soft receptor-state prior audit (forces only this target rule):
pixi run -e dev snakemake -f --cores 4 results/audit/pocket_prior_summary.json

# Run the opt-in GATE-001 Stage-0 fail-closed archive check:
pixi run -e dev snakemake -f --cores 4 results/audit/stage0_verdict.json

# Reproduce a live empirical GATE-001 verdict by supplying --metrics-json:
pixi run -e dev python scripts/run_stage0_gate.py \
  --config config/stage0_gate.yaml \
  --metrics-json /path/to/stage0_live_metrics.json \
  --out results/audit/stage0_verdict.json

# After `pixi run -e dev replay` emits logs/09_verification_passed.ok, install gnina v1.3.3 and run risk triage:
pixi run -e gnina-audit install-gnina
pixi run -e gnina-audit snakemake -n --cores 4 \
  --config opt_in_audits='{enable_prospective_risk_triage: true}'
pixi run -e gnina-audit risk-triage-audit

# Run the unblinded Stage-10 post-mortem audit (requires local gitignored data/raw/ unblinded inputs):
pixi run -e default python scripts/run_postmortem_analysis.py --workers 8
```
