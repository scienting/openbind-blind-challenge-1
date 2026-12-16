# Stage 01 — Cryptographic Input Acquisition and Offline MSA Provenance

Stage 01 locks every upstream file before a single structure enters analysis or scoring.
We pin all raw challenge inputs, RCSB PDB depositions, and Chemical Component Dictionary (CCD) definitions with [`provsnap`](https://github.com/scienting/provsnap) lockfiles.
We also cache all `4` canonical multiple sequence alignment (`.a3m`) files—plus `4` OpenFold3 symlinks—offline with SHA-256 verification.

## Inputs and Artifacts

| Asset | Path | Count | Verification |
|---|---|---:|---|
| OpenBind Challenge 1 + ZIKV RCSB lock | [`data/manifests/openbind1_inputs.lock`](../../data/manifests/openbind1_inputs.lock) | `711` files | `711/711` `raw_sha256` matched (`Apache-2.0` + `CC0-1.0`) |
| Flavivirus homolog holo lock | [`data/manifests/flavivirus_homolog_holo.lock`](../../data/manifests/flavivirus_homolog_holo.lock) | `28` files | `28/28` `raw_sha256` matched (`CC0-1.0`) |
| ZIKV CCD definitions lock | [`data/manifests/zikv_ccd.lock`](../../data/manifests/zikv_ccd.lock) | `216` files | `216/216` `raw_sha256` matched (`CC0-1.0`) |
| Frozen `195-aa` offline MSA cache | [`data/msa/195aa/manifest.json`](../../data/msa/195aa/manifest.json) | `4` canonical `.a3m` (`+4` symlinks) | Exact SHA-256 checked on every run |
| Canonical `7H2O` reference PDB | [`data/holo_library/ref_7h2o_canonical.pdb`](../../data/holo_library/ref_7h2o_canonical.pdb) | `1` PDB (`1,476` heavy atoms) | Byte-identical to `receptors_154/7H2O.pdb` |
| Pinned apo `29HN` lattice mmCIF | [`data/holo_library/pdb_000029hn.cif.gz`](../../data/holo_library/pdb_000029hn.cif.gz) | `1` mmCIF (`1.774 Å`) | Symmetry-clearance reference frame |
| Challenge blinded SMILES table | [`data/triage/openbind-blind-challenge-1-TEST-BLINDED.csv`](../../data/triage/openbind-blind-challenge-1-TEST-BLINDED.csv) | `400` ligands | Verified against Hugging Face `openadmet/openbind-blind-challenge-1` |

All **`955 / 955`** upstream raw files verify cleanly with zero mismatches ([`results/audit/MODEL_PROVENANCE.json`](../../results/audit/MODEL_PROVENANCE.json)).
See [`CHECKPOINTS.md`](../../CHECKPOINTS.md) and [`data/README.md`](../../data/README.md) for SHA-256 digests, all `24` Stage-01 manifest entries, and directory layout.

## Design Decisions and Guardrails

1. **Zero online MSA calls at inference time:** Both co-folding engines read the same frozen `195-aa` (`NS2B` `A:50–88` + `NS3` `B:16–171`) `.a3m` cache under `data/msa/195aa/` with `--use_msa_server false`. Freezing the MSA stops server drift and removes per-target search overhead.
2. **Strict public-data boundary:** No private or unpinned data enters the pipeline. We excluded third-party refreshes and blocked PubChem scrapes from every lockfile; every structure traces to public RCSB depositions (`CC0-1.0`) or official challenge inputs (`Apache-2.0`).
3. **Why `mode=replay` skips raw download:** Replay does not need `955` raw mmCIFs. Rebuilding Stage-08 outputs from verified co-folding archives requires only lockfile presence alongside `verify_msa_cache` (exact SHA-256 checks on all offline `.a3m` files). In `mode=full_gpu`, `verify_provenance` runs [`scripts/verify_provenance.py`](../../scripts/verify_provenance.py) (`--scope v2-active --no-write`) to audit `snapshot.lock` headers and raw file counts; per-file `raw_sha256` verification runs via `provsnap verify` and `tests/test_license_and_provenance.py`.

## Scripts and Snakemake Rules

- **Snakemake rules:** [`workflow/rules/01_data.smk`](../../workflow/rules/01_data.smk) defines `fetch_provsnap_dataset`, `bootstrap_reference_7h2o`, `verify_msa_cache`, and `verify_provenance`.
- **Snakemake drivers:** [`scripts/extract_canonical_7h2o.py`](../../scripts/extract_canonical_7h2o.py) extracts canonical `195-aa` (`1,476` heavy atoms) `ref_7h2o_canonical.pdb` from raw `pdb_00007h2o.cif.gz` in `mode=full_gpu`. [`scripts/verify_provenance.py`](../../scripts/verify_provenance.py) audits lockfiles, raw export headers, and license policy.
- **Standalone CLI and shared helper:** [`scripts/fetch_zikv_pdb_ids.py`](../../scripts/fetch_zikv_pdb_ids.py) verifies or regenerates `data/manifests/zikv_pdb_ids.txt` via RCSB Search API v2. [`scripts/prepare_msa_and_ost.py`](../../scripts/prepare_msa_and_ost.py) built the frozen `195-aa` `.a3m` cache and the `10` OpenStructure `2.12.0` parity JSONs (`data/benchmark_142/ost_parity/`), and Stages 07–08 also import its constants at runtime.

## Reproduction

```bash
# Verify data/manifests/zikv_pdb_ids.txt against live RCSB Search API v2 (network, read-only):
pixi run -e dev python scripts/fetch_zikv_pdb_ids.py --as-of 2026-12-09 --check

# Dry-run Stage 01 in replay and full_gpu modes:
pixi run -e dev snakemake -n --cores 1 logs/01_provenance_verified.ok
pixi run -e dev snakemake -n --cores 1 logs/01_provenance_verified.ok --config mode=full_gpu

# Verify lockfiles and offline 195-aa MSA caches (mode=replay, CPU, < 2 s):
pixi run -e dev snakemake --cores 1 logs/01_provenance_verified.ok

# Sync & export all 955 raw files from locked manifests (wwPDB 2026_50, as_of=2026-12-09) and run full audit:
pixi run -e dev snakemake --cores 4 logs/01_provenance_verified.ok --config mode=full_gpu

# Test a single dataset fetch rule (openbind1_inputs, flavivirus_homolog_holo, or zikv_ccd):
pixi run -e dev snakemake --cores 1 logs/01_raw_zikv_ccd.ok --config mode=full_gpu
```
