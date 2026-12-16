# Stage 07 — Dual-Engine Template-Free Co-Folding and A5 Fragment Merges

Stage 07 builds the candidate pool for all `278` unlocked Blind-400 targets from two independent, unmodified public co-folding checkpoints: `Protenix-v1` and `OpenBind-0` OpenFold3. Together they generate `5,560` raw mmCIF poses, `20` per target. Stage 07 also builds `81` two-fragment crystallographic tie-breakers (`A5` merges).

## Models, Cutoffs, and Inference Guardrails

We keep Track 2 template-free and un-fine-tuned as a self-imposed generalization guardrail, even though official challenge rules permit public PDB templates and fine-tuning. Both engines disable protein templates, skip online MSA servers, and apply zero pocket or contact constraints. Both read identical frozen `195-aa` `.a3m` caches from `data/msa/195aa/`.

| Engine & Checkpoint | License | Runtime & Flags | Sampling Budget (`20` poses/target) |
|---|---|---|---|
| **Protenix-v1** `protenix_base_20250630_v1.0.0` (Zhang et al., 2026) | `Apache-2.0` (do not substitute non-commercial `Protenix-v2`) | `protenix==2.0.0`, `LAYERNORM_TYPE=torch`, `N_cycle = 10`, `N_step = 200`, `dtype = bf16`, `--use_template false`, `--use_tfg_guidance false` | `10` seeds (`101, 202, ..., 1010`) × `1` sample = `10` poses |
| **OpenBind-0** `of3-ob-2025-06-30-174k.pt` (Nelen et al., 2026) | `Apache-2.0` code & weights; AWS Open Data `CC-BY-4.0` | `openfold3==0.5.1`, `bf16-mixed`, `--use_templates false`, `--use_msa_server false` | `5` seeds × `2` diffusion samples = `10` poses |

Two independent audits verify OpenBind-0 compliance. First, `0/4,890` `state_dict` keys in `of3-ob-2025-06-30-174k.pt` match `pocket`, `constraint`, or `contact`. Second, auditing all `5,560` raw confidence JSONs confirmed identical realized OpenFold3 seeds `[912151271, 1239194420, 2006345357, 3968448422, 4170868291]` across all six chunks.

**Protenix `2.0.0` batch-order RNG (`Issue #380`):** Protenix ran across six multi-query JSON chunks covering all `278` unlocked targets, ordered by `data/triage/blind400_starting_structure_map.csv`. In `protenix==2.0.0`, `seed_everything` runs once outside the dataloader loop while MSA subsampling draws from the global RNG. Trajectories therefore depend on batch order. Exact re-generation requires replaying the archived `chunk_00..05_protenix.json` batches under `results/cofold_chunks/` rather than single-target JSONs.

**Pre-training cutoff (`2025-06-30`):** Both checkpoints share a `2025-06-30` PDB cutoff. Upstream pre-training therefore included `149/154` closed WT `P4_3 2 2` ZIKV holo structures, covering `137/142` (`96.48%`) of `ZIKV-Bench-142` (Škrinjar et al., 2026). We describe Track 2 strictly as un-fine-tuned, template-free co-folding rather than zero-shot fold generalization. Temporal out-of-distribution evidence rests solely on the `5` post-`2025-06-30` Batch-0 crystals (`9RM4`, `9RM6`, `9RM7`, `9QS2`, `9QSP`) and the `400` blinded challenge ligands.

## Chunking and Compute Footprint

The `278` unlocked targets split into six sequential chunks (`47 × 5 + 43`, Chunks `00`–`05`). Reference execution on Google Colab ([`stages/07_cofolding/cofold_colab.ipynb`](cofold_colab.ipynb)) ran on an NVIDIA L4 (`24 GB`, `sm_89`, `bf16-mixed`).

| Telemetry Metric | NVIDIA L4 Reference Run (Chunks `00`–`05`) |
|---|---|
| Peak GPU memory | `3.45 GiB` (`3,530 MiB` on Chunk 03; `3,482–3,530 MiB` across all six chunks) |
| Wall time | `3.1–4.4 h`/chunk (`22.2 h` total, `~288 s`/target mean) |
| Archive footprint | `~257 MB` (`244.9 MiB`) compressed raw mmCIFs + confidence JSONs, pinned in [`results/cofold_chunks/SHA256SUMS.txt`](../../results/cofold_chunks/SHA256SUMS.txt) |

**Legacy inline soak skipped (`E3`, `0/400` in `submission.zip`):** `workflow/rules/07_cofolding.smk` passes `--skip-inline-relax`. That flag bypasses the legacy inline soak helper `E3` (`scripts/cofold_utils.py::relax_ligand_in_soak_field_mmff94s`, `max_its=100`). Stage-08 `scripts/select_and_assemble.py` ignores the legacy `exported_pdbs/`, `relax_stage/`, and `all_pose_pdbs/` directories and ingests raw `.cif` coordinates exclusively.

## Two-Fragment Crystallographic Tie-Breakers (`A5`)

[`scripts/build_fragment_merges.py`](../../scripts/build_fragment_merges.py) builds `81` hygiene-passing `A5` two-fragment merges from public S1 crystal pairs, inspired by Fragmenstein (Ferla et al., 2025). That set spans `10` locked and `71` unlocked targets. Excluding the `blind_challenge_192` guard leaves `70` Track-2 co-fold targets. Refinement runs through the `E4` all-`MMFF94s` soak ladder in `relax_in_soak_ph48_mmff94s` (`0.20..0.85 Å`, `k=80..8`), with Recovery Step 4 calling standalone `E1` from `prep/soak.py`. Empirically, `A5` acts as a near-zero-utility tie-breaker. It scored `0/400` direct wins (`0/277` in `base_assembly.zip`, `0/276` in `submission.zip`) and supplies only an indirect `+0.30 * a5_agree` CORE term across those `70` targets. See [`stages/08_assembly/README.md`](../08_assembly/README.md) for full `E1`–`E4` and `T1` soak-engine attribution.

## Scripts, Checkpoints, and Snakemake Rules

- **Snakemake rules:** [`workflow/rules/07_cofolding.smk`](../../workflow/rules/07_cofolding.smk) defines `run_cofold_chunk`, `build_fragment_merges`, and `verify_cofold_chunks`.
- **Drivers:** [`scripts/run_batched_cofold.py`](../../scripts/run_batched_cofold.py), [`scripts/cofold_utils.py`](../../scripts/cofold_utils.py), [`scripts/build_fragment_merges.py`](../../scripts/build_fragment_merges.py), and [`stages/07_cofolding/cofold_colab.ipynb`](cofold_colab.ipynb).
- **Checkpoints:** Manifest accounting totals `146` entries. Of those, `138` tracked files comprise [`results/cofold_chunks/SHA256SUMS.txt`](../../results/cofold_chunks/SHA256SUMS.txt), `54` chunk metadata files under [`results/cofold_chunks/`](../../results/cofold_chunks/), [`results/poses/a5_merges_blind400/a5_merges_blind400_manifest.json`](../../results/poses/a5_merges_blind400/a5_merges_blind400_manifest.json) with `81` SDFs, and [`results/poses/batch0_cofold_validation.json`](../../results/poses/batch0_cofold_validation.json). Six `release_asset` raw mmCIF tarballs and `2` `generated_on_demand` entries (optional Colab exports/logs and `logs/07_cofold_chunks_verified.ok`) complete the ledger. See [`CHECKPOINTS.md`](../../CHECKPOINTS.md) and [`results/README.md`](../../results/README.md) for exact hashes.

## Reproduction

```bash
# Verify SHA-256 digests of all six raw co-folding chunk tarballs (replay mode):
pixi run -e dev snakemake --cores 1 logs/07_cofold_chunks_verified.ok

# Re-execute all six GPU chunks inside containers/cofold.sif (mode=full_gpu):
pixi run -e dev snakemake --cores 4 --resources gpu=1 --use-singularity \
  --singularity-args "--nv --bind $PWD,/path/to/public_weights:/weights" \
  logs/07_cofold_chunks_verified.ok --config mode=full_gpu
```
