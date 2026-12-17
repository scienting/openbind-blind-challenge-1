# Stage 02 — Native-Frame Structure Analysis and Mol\* Exports

Stage 02 analyzes all `243` [`provsnap`](https://github.com/scienting/provsnap)-locked RCSB structures (`237` ZIKV and `6` closed flavivirus homologs; `309` protease units total).
We keep raw mmCIFs in native crystal coordinates for `2Fo-Fc` and `Fo-Fc` map interpolation and periodic symmetry-mate distances, while aligning every unit onto canonical `7H2O.pdb`.
The pipeline writes `15` tracked Parquet tables under [`data/processed/`](../../data/processed/), [`results/audit/crystallographic_stats.json`](../../results/audit/crystallographic_stats.json), and [`results/molstar/channels/solvent_channels_summary.json`](../../results/molstar/channels/solvent_channels_summary.json).
Four on-demand Mol\* (`.mvsx`) exporters render companion scenes under [`config/molstar_style.yaml`](../../config/molstar_style.yaml).
See [`CHECKPOINTS.md`](../../CHECKPOINTS.md), [`data/README.md`](../../data/README.md), and [`results/README.md`](../../results/README.md) for all `18` Stage-02 manifest entries.

## wwPDB Validation Audit of Boundary and Outlier Structures

To verify every empirical cutoff in [`structure_analysis/types.py`](../../src/scienting/openbind1/structure_analysis/types.py) and [`structure_analysis/geometry.py`](../../src/scienting/openbind1/structure_analysis/geometry.py), we audited six official Full wwPDB X-ray Validation Reports (`wwPDB-VP 2.49`, `MolProbity 4-5-2 / Phenix 2.0`, `Engh & Huber 2001` geometry).

| Audit target | PDB (Res., protocol) | Local script metric | Key wwPDB report findings | Calibration outcome |
|---|---|---|---|---|
| `PEPTIDE_BOND_DEV_WARN_A = 0.15 Å` | **`7HOT`** (`1.59 Å`, PanDDA 4-state) | `max_dev = 0.2972 Å` (`B:Asn152[C]→Gly153`, `1.6262 Å`) | `5` `C–N` outliers (`B:152` `Z = 17.62`, `RMSZ = 2.01`); **Sec. 5.8 flags 2 chain breaks** (`1.63 / 1.62 Å`) | Severe distortion and chain break; `0.15 Å` catches it cleanly |
| `PEPTIDE_BOND_DEV_WARN_A = 0.15 Å` | **`7HOY`** (`1.66 Å`, PanDDA 5-state) | `max_dev = 0.1449 Å` (`A:Gly69[A]→Asn70[A]`, `1.4739 Å`) | `4` Chain B `C–N` outliers (`B:164` `Z = 9.06`, `RMSZ = 1.28`), `B:164` clash (`1.75 Å`), `0` chain breaks | Boundary pocket strain right below `0.15 Å` |
| `PEPTIDE_BOND_DEV_WARN_A = 0.15 Å` | **`7HP2`** (`1.54 Å`, PanDDA 4-state) | `max_dev = 0.0791 Å` (`B:Asn152[D]→Gly153`, `1.4081 Å`) | **`0` `C–N` bond outliers** (all bond outliers are carbonyl `C–O`), `0` chain breaks | Clean `C–N` backbone; tightening to `0.070 Å` would false-flag it |
| `B:Asp129` singleton `g+` rotamer | **`7I9Z`** (`2.29 Å`, BUSTER `2.10.4`) | `B:Asp129` $\chi_1 = +36.19^\circ$ (`g+`, `B = 70.3–73.8 Å²`) | `0` bond outliers; `B:129` is rotamer-valid **but the `#1` worst RSRZ outlier (`RSRZ = 2.8`)**; `A1B8O` `RSCC = 0.78` | Keep `asp129_rotamer = "g+"` in tables, but fold into `compact_g-` |
| `TYR161_COMPACT_MAX_SHIFT_A = 1.0 Å` (upper `compact`) | **`7HOQ`** (`1.43 Å`, PanDDA 4-state) | `B:Tyr161.OH` shift `0.9467 Å` (`B = 76.0 Å²`); `max_dev = 0.1071 Å` | **`B:161` is the `#4` worst RSRZ outlier (`RSRZ = 3.8`)**; weak ligand `A1BGZ` (`RSCC = 0.64`); `0` chain breaks | Sole crystal within `0.1 Å` below `1.0 Å` has weak `B:Tyr161` density |
| `TYR161_COMPACT_MAX_SHIFT_A = 1.0 Å` (lower `expanded`) | **`7IAD`** (`2.35 Å`, BUSTER `2.10.4`) | `B:Tyr161.OH` shift `1.2974 Å` (`B = 73.6 Å²`); `max_dev = 0.0398 Å` | `0` bond, angle, planarity, Ramachandran, or `B:161` RSRZ outliers (`RMSZ = 0.69`); `A1B9I` `RSCC = 0.86` | Clean lower bound confirming the `[0.95, 1.30] Å` bimodal gap |

Two methodological rules follow from this audit.

- **Empirical `C–N` deviation scale:** Backing out $\sigma = (\text{Observed} - \text{Ideal}) / Z$ from `7HOT`, `7HOY`, and `7HOQ` at ideal `1.33 Å` yields $\sigma(\text{C–N}) \approx 0.010\text{–}0.015\text{ Å}$, placing `|Z| > 5` near `0.055–0.075 Å`. Keeping `PEPTIDE_BOND_DEV_WARN_A = 0.15 Å` (~`10–15σ`) isolates severe distortions and Section 5.8 chain breaks without false-flagging clean PanDDA entries such as `7HP2`. It also matches `scripts/apply_hygiene_rules.py` and `validation/gates.py`.
- **Single-conformer evaluation:** Multi-state PanDDA entries complicate validation tables. In `wwPDB-VP 2.49`, Section 5.1 evaluates the minimum-deviation altloc and stamps that value onto every altloc row. By contrast, `select_best_altloc_heavy_atoms` scores the highest-occupancy conformer directly. It finds `0` cross-altloc mismatches inside the canonical domain across all `237` mmCIFs.

## Density Stratification, Pocket Sets, and Solvent Channels

- **Difference maps and closed-state classification (`experimental_benchmark.py`):** `map_fofc_max_abs_sigma` evaluates `pdbx_DELFWT`/`pdbx_DELPHWT` maps across `153` `P4_3 2 2` orthosteric ligands: mean `2.62 σ`, median `2.44 σ`, range `0.77–6.50 σ`. Closed-hairpin alignment resolves `56` closed non-`P4_3 2 2` entries (`5GJ4`, `5GPI`, `7IAQ–7IAU`) versus `11` open or displaced entries. Only three entries are cryo-EM.
- **Gold vs. PanDDA Silver density regimes (`ligand_density_quality.parquet`; Pearce et al., 2017; Meyder et al., 2017):** Unstratified averages hide two regimes. Across `Box 1: Orthosteric` (`n = 170`, mean `EDIAm = 0.391`), the table blends `46` Gold, `101` Silver, and `23` excluded instances. Across the full `P4_3 2 2` corpus (including `3` `Box 2: Allosteric` rows), unitary-occupancy **Gold** complexes (`n = 47`: mean `RSCC = 0.902`, `EDIAm = 0.697`, occupancy `0.972`) separate cleanly from partial-occupancy **PanDDA Silver** complexes (`n = 103`: mean `RSCC = 0.800`, `EDIAm = 0.247`, occupancy `0.697`). Superposed ground-state density dilutes raw `2Fo-Fc` `EDIAm` in the Silver regime.
- **Pocket residue sets and symmetric side-chain canonicalization (`structure_analysis/{types,geometry,alignment,interactions}.py`):** `ORTHOSTERIC_POCKET_RESIDUES` holds `18` core residues; `CORE_LEAD_POCKET_RESIDUES` adds `B:Gly153`, `B:Val155`, and `B:Gly159`, while `EXTENDED_POCKET_RESIDUES` adds `B:Val154`, `B:Val36`, and `B:Val52` and omits single-hit `A:Leu86`. Across `165` `P4_3 2 2` holo complexes in `p4322_residue_contacts.parquet`, `B:Gly153`, `B:Val155`, and `B:Gly159` contact `23.0%` (`38`), `24.2%` (`40`), and `11.5%` (`19`) of ligands, whereas `A:Leu86` contacts `0.6%` (`1`). Ring-label flips distort raw RMSF. `canonicalize_symmetric_sidechain_atoms` resolves `21/167` (`12.6%`) `CD1/CD2`+`CE1/CE2` inversions on `B:Tyr150`, cutting its `heavy_rmsf_a` from `0.4948` to `0.1929 Å` while keeping `(b_iso, occ)` paired to swapped atoms. That fix removes `B:Tyr150` from the top-10 flexible residues and lowers `S1_FLOOR_RESIDUES` mean heavy-atom RMSD to `0.3904 Å` (`B:Asp129` `0.8145 Å`, `B:Tyr161` `0.6258 Å`, `B:Ala132` `0.4115 Å`). Backbone checks follow Engh & Huber (1991). `compute_backbone_peptide_stats` applies Proline-aware ideals (`1.341 Å` Pro / `1.329 Å` non-Pro), and `alignment.py`/`interactions.py` support ligand-matched altloc selection with per-atom fallback.
- **Periodic `26`-connected solvent-channel percolation (`solvent_channels.py`, `export_molstar_channels.py`):** Best-altloc deduplication prevents multi-conformer atom inflation in clearance grids. On `7H2O` at `0.50 Å` spacing ([`results/molstar/channels/solvent_channels_summary.json`](../../results/molstar/channels/solvent_channels_summary.json)), `scipy.spatial.cKDTree` and `26`-connected periodic percolation resolve an **`11.3 Å`** bulk soaking highway (`r = 5.65 Å` in the `a–b` plane), **`7.1 Å`** pocket access (`r = 3.55 Å`), and **`10.46 Å`** maximum clearance radius. Percolation along the `c` axis pinches off between `6.0` and `7.0 Å` (`r = 3.0–3.5 Å`). Matthews coefficients span `1.81–2.34` alongside `P4_3 2 2` lattice breathing (`cell_a = 40.992–43.010 Å`, `cell_c = 214.180–218.130 Å`).

## Scripts and Snakemake Rules

- **Snakemake rules:** [`workflow/rules/02_structure_analysis.smk`](../../workflow/rules/02_structure_analysis.smk) defines `analyze_raw_structures` plus four explicit-target Mol\* rules (`export_molstar_ensembles`, `export_molstar_pocket_features`, `export_molstar_density`, `export_molstar_channels`).
- **Driver scripts:** [`scripts/analyze_structures.py`](../../scripts/analyze_structures.py) runs core table generation, while [`scripts/export_molstar_ensembles.py`](../../scripts/export_molstar_ensembles.py), [`scripts/export_molstar_pocket_features.py`](../../scripts/export_molstar_pocket_features.py), [`scripts/export_molstar_density.py`](../../scripts/export_molstar_density.py), and [`scripts/export_molstar_channels.py`](../../scripts/export_molstar_channels.py) build `.mvsx` scenes.

## Reproduction

```bash
# Run Stage-02 raw structure/density/geometry/SASA analysis directly (requires data/raw/):
pixi run -e dev python scripts/analyze_structures.py

# Or via Snakemake in mode=full_gpu (pass -F on a fresh clone to rebuild tracked outputs):
pixi run -e dev snakemake -F --cores 4 results/audit/crystallographic_stats.json --config mode=full_gpu
```
