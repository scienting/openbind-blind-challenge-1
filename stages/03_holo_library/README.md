# Stage 03 — Closed `P4_3 2 2` Holo Library and `ZIKV-Bench-142`

Stage 03 converts raw RCSB depositions into a standardized crystallographic prior for ZIKV NS2B–NS3 protease (`cZiPro`) and freezes `ZIKV-Bench-142`.

## Crystallographic Manifold and Curation Funnel

Mixing open conformations, allosteric surface fragments, and secondary dual-site copies silently corrupts template transfer.
We separate entry-level filtering from ligand-instance purging across the `243` initial structures (`237` ZIKV + `6` closed flavivirus homologs).

| Funnel stage | Unique PDBs | Ligand entries / units | Notes |
|---|---:|---:|---|
| Excluded cryo-EM non-protease | `3` | — | Fab/Envelope entries `8CXG`, `8CXH`, `8CXI` |
| Closed non-`P4_3 2 2` ZIKV manifold (`pocket_plasticity.parquet`) | `56` | `109` units | Includes apo, covalent, and multi-chain crystals (`5GJ4` [Phoo et al., 2016], `5GPI` [Zhang et al., 2016], `5LC0` [Lei et al., 2016]) |
| Retained non-`P4_3 2 2` S1 holos | `31` | `33` entries | `16` `P2_1 2_1 2_1` (`18`), `13` `P4_3 2_1 2` (`7IAQ–7IAX`, `7IAZ`, `7IB1`, `7VXX`, `9RGF`, `9RGG`; excluding non-S1 `7IAY`, `7IB0`), `1` `P3_2 2 1`, `1` `P2_1 2 2_1` |
| Standardized closed WT `P4_3 2 2` holos | `154` | `154` entries | From `167` `P4_3 2 2` depositions; aligned to `7H2O.pdb` (`1,476` heavy atoms, `0` OXT) |
| **Clean ZIKV S1 holo catalog** (`s1_holo_catalog.csv`) | **`185`** | **`187` entries** | Non-`P4_3 2 2` entries supply `3/400` top `best_s1_template`, `11/400` `best_tan_s1`, and `23/400` `top5_s1` hits |
| **`ZIKV-Bench-142`** (`data/benchmark_142/targets.csv`) | **`142`** | **`142` targets** | Non-covalent `P4_3 2 2` orthosteric holos (`HA <= 36`, zero macrocycles) + `10` OpenStructure `2.12.0` parity JSONs |

Ligand-instance purging enforces two strict rules:

- **Blacklist and deduplication:** We purge `27` non-S1-only CCDs (open `Ala125`, Box-2, `P4_3 2_1 2` `Trp50/Lys54`, back-of-S1 `Glu104/Pro101`, and pure S2/S3 `7H1P:US7`). We also strip `16` secondary or non-S1 copies across `13` dual-site crystals (recorded in [`s1_holo_catalog.json`](../../data/holo_library/s1_holo_catalog.json)).
- **Matched-atom S1 overlap:** Template matching requires S1-pocket overlap directly on the matched MCS atoms. That gate blocks S2/S3-tail hijacking such as `7HP0:A1BGL` on `blind_challenge_330`.

## Two-Residue Pocket Plasticity

Across closed `P4_3 2 2` structures ([`results/audit/crystallographic_stats.json`](../../results/audit/crystallographic_stats.json)), the catalytic triad remains rigid (`0.2051 Å` mean heavy-atom RMSD on `n = 167`; `0.2045 Å` on `n = 154`).
The six `S2_CATALYTIC_ANCHOR_RESIDUES` (`B:His51`, `B:Asp75`, `B:Ser135`, `B:Asn152`, `A:Asp83`, `A:Phe84`) behave similarly: mean heavy-atom RMSD is **`0.2316 Å`** across `n = 167`, **`0.2319 Å`** across `n = 165` holos, and **`0.2344 Å`** across `n = 154` standardized WT holos.
By contrast, `S1_FLOOR_RESIDUES` averages **`0.3904 Å`** on `n = 167` (`0.4004 Å` on `n = 154`) after Stage-02 symmetric side-chain canonicalization, with residual variance driven by `B:Asp129` (`0.8145 Å` RMSF) and `B:Ala132` (`0.4115 Å`).
Conformational motion concentrates on just two side chains (`B:Tyr161` RMSF `0.6258 Å` and `B:Asp129` RMSF `0.8145 Å`):

| Pocket residue | `n = 154` standardized WT holos | `n = 167` closed `P4_3 2 2` | Maximum heavy-atom shift |
|---|---|---|---|
| **`NS3:Tyr161`** | `71.4%` compact (`110`) / `28.6%` expanded (`44`) | `73.7%` compact (`123`) / `26.3%` expanded (`44`) | **`2.73 Å`** `OH` (`2.7284 Å`, `7IAP`) |
| **`NS3:Asp129`** | `75.3%` `t` (`116`) / `24.0%` `g-` (`37`) / `0.6%` `g+` (`1`, `7I9Z`) | `76.6%` `t` (`128`) / `22.8%` `g-` (`38`) / `0.6%` `g+` (`1`, `7I9Z`) | **`4.09 Å`** `OD` (`4.0927 Å`, `7I9Z` `g+`; **`3.05 Å`** [`3.0548 Å`, `7HOK`] within `t`/`g-`) |

## Checkpoints and Catalogs

Stage 03 tracks **`223`** Git-checked files in [`results/audit/checkpoint_manifest.json`](../../results/audit/checkpoint_manifest.json).
Key anchors include [`CATALOG.csv`](../../data/holo_library/mmcif_categorized/CATALOG.csv), [`s1_holo_catalog.csv`](../../data/holo_library/s1_holo_catalog.csv), [`aligned_s1_ligands/`](../../data/holo_library/aligned_s1_ligands/) (`187` SDFs), [`receptors/`](../../data/holo_library/receptors/) (`5` PDBs), selectively tracked [`receptors_154/`](../../data/holo_library/receptors_154/) (`10` medoid and Track-1 PDBs), [`p4322_154_lddt_lp_rank.csv`](../../data/holo_library/p4322_154_lddt_lp_rank.csv), symmetry-wall and water manifests, [`data/benchmark_142/targets.csv`](../../data/benchmark_142/targets.csv), and [`data/benchmark_142/ost_parity/`](../../data/benchmark_142/ost_parity/) (`10` JSONs).
See [`CHECKPOINTS.md`](../../CHECKPOINTS.md) and [`data/README.md`](../../data/README.md) for the exhaustive file list and SHA-256 digests.

## Scripts and Snakemake Rules

- **Snakemake rules:** [`workflow/rules/03_holo_library.smk`](../../workflow/rules/03_holo_library.smk) defines `categorize_mmcifs`, `build_holo_library`, `build_benchmark_142`, and `standardize_receptors`.
- **Driver scripts:** [`scripts/categorize_mmcifs.py`](../../scripts/categorize_mmcifs.py), [`scripts/build_holo_library.py`](../../scripts/build_holo_library.py), [`scripts/build_benchmark_142.py`](../../scripts/build_benchmark_142.py), and [`scripts/standardize_receptors.py`](../../scripts/standardize_receptors.py) execute the four rules in sequence.

## Reproduction

```bash
# Dry-run or execute all Stage-03 rules in mode=full_gpu (pass -F on a fresh clone to rebuild tracked targets):
pixi run -e dev snakemake -F --cores 4 \
  data/holo_library/mmcif_categorized/CATALOG.csv \
  data/holo_library/receptors_154/7H2O.pdb \
  --config mode=full_gpu
```
