# Stage 04 — Blind-400 Chemical Triage, Splits, and Ligand Prep Audit

Stage 04 runs S1-only chemical triage across the `400` blinded ligands and builds zero-leakage benchmark splits on `ZIKV-Bench-142`.
It also maps induced-fit receptor quadrants, partitions Blind-400 between Track 1 and Track 2, and audits `pH 4.8` ligand protonation.

## Routing and Zero-Leakage Splits

- **Locked-122 vs. Unlocked-278 routing ([`blind400_starting_structure_map.csv`](../../data/triage/blind400_starting_structure_map.csv)):** Chemical triage first defines high-coverage tiers at `mcs_s1_cov >= 0.75` and `tan_s1 >= 0.45`: `222` `T1` leads and `16` `F1` fragments. Final locking (`single_p4322_donor`) in [`scripts/build_compatibility_matrix.py`](../../scripts/build_compatibility_matrix.py) is stricter. Locking to Track 1—the `cQM-IntCycle` semiempirical QM physics trunk—requires clearing every 3D compatibility gate: `eff_vdw >= 0.80`, `mmff_strain <= 15.0 kcal/mol`, `d_D129_OD <= 7.5 Å`, and no symmetry-wall clash below `2.2 Å`. Candidates also require `stereo_valid`, `s1_ifp_count > 0`, a `P4_3 2 2` donor with `template_rscc >= 0.78`, and no substructure illusion. Tier-specific coverage rules then lock `104` `T1` leads (`mcs_cov >= 0.80`; `118` unlock) plus `18` fragments (`12` `F1` and `6` `F2a` clearing bidirectional `tmpl_cov >= 0.70`, `mcs_cov >= 0.80`, `d_D129_OD <= 6.0 Å`). The remaining `278` unlocked targets route to Track 2 co-folding.
- **Zero-leakage benchmark splits ([`benchmark_splits.json`](../../data/benchmark_142/benchmark_splits.json)):** `ZIKV-Bench-142` enforces Crystal-LOO, Series-LOO, and a `2025-01-01` temporal split (`44` train / `98` test). A separate post-`2025-06-30` temporal holdout ([`unseen17_manifest.csv`](../../data/benchmark_142/unseen17_manifest.csv)) tracks `17` newer closed crystals (`5` in `ZIKV-Bench-142` plus `12` non-`P4_3 2 2`).

## `pH 4.8` Protonation Audit

Audit tables live in [`ligand_prep_telemetry.csv`](../../data/triage/ligand_prep_telemetry.csv) and [`ligand_prep_audit.json`](../../data/triage/ligand_prep_audit.json).

- **Charge distribution:** Post-preparation `pH 4.8` charges span **`{0: 49, +1: 335 [83.75%], +2: 16 [4.00%], +3: 0}`**: `351/400` (`87.75%`) are cationic, with `0/400` stereochemical deltas. Strong bases already `+1` at `pH 7.4` account for `328/400` (`82.0%`), splitting into `327` aliphatic amines and `1` amidine/guanidine.
- **Rule-engine `pH 7.4 -> 4.8` flips (`34/400`, `8.5%`):** Flips comprise `14` benzimidazoles, `7` imidazoles, `4` resonant 2-/4-aminopyridines or quinolines (`7` rows carry the broader `aminopyridine` tag), and `10` carboxylic acids, minus `1` benzimidazole/acid overlap. By contrast, `charge_changed_at_ph48_count = 354/400` in [`crystallographic_stats.json`](../../results/audit/crystallographic_stats.json) counts net charge shifts relative to raw CSV input SMILES: `351` cations plus `3` input `-1` carboxylates.
- **Cosolvent `pKa` qualification:** Cosolvent shifts stay modest. In `20% v/v` DMSO, `30% w/v` PEG 2000, and `I ≈ 0.68 M`, apparent carboxylic-acid `pKa` shifts by `~+0.32–0.44` log units (Wallace et al., 2023). Activated aromatic acids therefore retain substantial `COO-` populations at bulk `pH 4.8`; Stage 05 ([`prepare_protomers.py`](../../scripts/prepare_protomers.py)) enumerates dual `COO-/COOH` protomers across all `10` carboxylic acids. Likewise, aqueous piperazine has `pKa2 = 5.35 ± 0.04` (Khalili et al., 2009), so the monocationic `dmat <= 3` rule in frozen `v1` serves as a deterministic modeling convention.
- **Opt-in `v2_ph48` hardening ([`protonation.py`](../../src/scienting/openbind1/prep/protonation.py)):** Default `v2_ph48=False` leaves `ligand_prep_telemetry.csv`, `prepare_protomers.py`, and `submission.zip` untouched. Opt-in `v2_ph48=True` enables tautomer-invariant acidic tetrazoles, secondary-piperazine `d == 3` protonation (excluding N-aryl/acyl/sulfonyl rings), idempotent activated-carboxylate handling, `Br` EWG support, and targeted 3-aminopyridine and para-`N1` 4-aminopyrimidine fixes.

See [`CHECKPOINTS.md`](../../CHECKPOINTS.md) and [`data/README.md`](../../data/README.md) for all `12` tracked Stage-04 checkpoints, supporting triage and receptor-mapping tables, and SHA-256 digests.

## Scripts and Snakemake Rules

- **Snakemake rules:** [`workflow/rules/04_triage_and_splits.smk`](../../workflow/rules/04_triage_and_splits.smk) defines `build_triage`, `build_benchmark_splits`, `map_receptors`, `build_compatibility_matrix`, and `audit_ligand_prep`.
- **Driver scripts:** [`scripts/build_triage.py`](../../scripts/build_triage.py), [`scripts/build_benchmark_splits.py`](../../scripts/build_benchmark_splits.py), [`scripts/map_receptors.py`](../../scripts/map_receptors.py), [`scripts/build_compatibility_matrix.py`](../../scripts/build_compatibility_matrix.py), and [`scripts/audit_ligand_prep.py`](../../scripts/audit_ligand_prep.py) implement the five rules.

## Reproduction

```bash
# Dry-run or execute all Stage-04 rules in mode=full_gpu (pass -F on a fresh clone to rebuild tracked targets):
pixi run -e dev snakemake -F --cores 4 \
  data/triage/blind400_starting_structure_map.csv \
  data/holo_library/receptor_mapping_per_target.csv \
  data/triage/ligand_prep_telemetry.csv \
  --config mode=full_gpu
```
