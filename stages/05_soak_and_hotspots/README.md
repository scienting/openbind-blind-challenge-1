# Stage 05 — Conserved Waters, MSCS Hotspots, and `pH 4.8` Soak Shells

Stage 05 builds the crystallographic solvent and protonation priors for Track 2. Specifically, it compiles the conserved water manifest across all `154` `P4_3 2 2` receptors, extracts the `131`-DMSO MSCS hotspot map, and enumerates `pH 4.8` ligand protomers and tautomers. It also builds the OpenMM `pH 4.8` crystal-soak shells and capped 6-span symmetry-mate wall.

## Crystallographic Soaking Chemistry (`pH 4.8`) and Exclusion Wall

Soaking chemistry governs protonation and pocket sterics across all `167` closed `P4_3 2 2` depositions in [`data/processed/experimental_methods_audit.parquet`](../../data/processed/experimental_methods_audit.parquet).

- **Acidic mother liquor:** Of `167` `P4_3 2 2` entries, `163` (`97.6%`) report crystallization pH, and all `163` fall in `pH 4.6–4.8`: `146` at `pH 4.8`, `17` at `pH 4.6`, and `4` omitted. Boolean buffer flags track the canonical cZiPro soak recipe of `0.20 M` `(NH4)2SO4`, `30% w/v` PEG 2000, and `0.10 M` NaOAc at `I ≈ 0.65–0.70 M` with `20% v/v` DMSO. Specifically, `162/167` flag PEG with `(NH4)2SO4` (`97.0%`), `164/167` flag acetate (`98.2%`), and `146/167` combine all three at `pH 4.8` (`87.4%`).
- **Cleft cosolvents:** [`scripts/build_mscs_hotspots.py`](../../scripts/build_mscs_hotspots.py) extracts `131` orthosteric `DMSO` molecules from `78` unique PDBs into [`data/holo_library/zicpro_mscs_hotspots.json`](../../data/holo_library/zicpro_mscs_hotspots.json). Another `11` PDBs resolve `12` cleft `SO4^2-` ions. We exclude all `12` from the DMSO hotspot map.
- **Capped 6-span symmetry-mate wall:** Across `170` `P4_3 2 2` orthosteric ligand instances, `26` sit `< 4.0 Å` from a symmetry mate: `15.29%` overall, spanning `15.4%` of fragments and `15.2%` of leads. Closer contacts persist in `21` instances at `< 3.5 Å` (`12.35%`) and `12` at `< 3.2 Å` (`7.06%`). To model this lattice boundary during clustering and soaking, [`scripts/build_soak_shells.py`](../../scripts/build_soak_shells.py) writes [`data/holo_library/p4322_symwall_6span_capped.pdb`](../../data/holo_library/p4322_symwall_6span_capped.pdb) with `6` chains `D..I`, `35` residues, `195` heavy atoms, and `0` H. Its six ACE/NME-capped spans cover `B:16–19`, `B:43(ALA)–44`, `A:66(ALA)–70`, `B:104–110`, `B:127–130`, and `B:160`, mutating clash-prone `A:GLU66` and `B:GLU43` to `ALA`. Final release gating does not rely on this static wall. Instead, `check_p4322_symmetry_clearance` in [`src/scienting/openbind1/validation/gates.py`](../../src/scienting/openbind1/validation/gates.py) enforces `>= 2.35 Å` clearance via live `gemmi` periodic `P4_3 2 2` search aligned to `pdb_000029hn.cif.gz`.
- **Catalytic `B:HIS51` Track-1 vs. Track-2 split:** Frozen Track-2 soak shells in `data/holo_library/receptors_soak_ph48/*.pdb` retain neutral `B:HIS51` as 17-atom `HID` while protonating `B:HIS47` as `+1` 18-atom `HIP`. That choice prevents `MMFF94s` phantom-H clashes during local minimization. By contrast, Track-1 `amber_prep.py` assigns `+1 HIP` to both `B:HIS51` and `B:HIS47` at `pH 4.8` (Everill et al., 2012). To keep frozen replay byte-identical while enabling harmonized `pH 4.8` studies, `scripts/prepare_protomers.py`, `scripts/build_soak_shells.py`, and `scripts/select_and_assemble.py` expose an opt-in `--his51-state {hid,hip}` flag defaulting to `hid`.

## Soak-Shell Consumers: `prep/soak.py` (`E1`) vs. Production Stage 08 (`E2`)

The repository separates the standalone mixed-potential minimizer in `src/` from the production Stage-08 soak engine.

- **`E1` (`src/scienting/openbind1/prep/soak.py::relax_ligand_in_soak_mmff94s`):** Custom NumPy L-BFGS-B solver combining intramolecular `MMFF94s` with `AMBER14`/`TIP3P` LJ12-6, `[7.5, 8.5] Å` $C^2$ switching, Halgren `DARAD=0.80` / `DAEPS=0.50` scaling, a polar-H LJ floor, and softened electrostatics $\varepsilon_{\text{eff}}(r) = 4r + 1.44/r$. Only `scripts/build_fragment_merges.py` Recovery Step 4 invokes `E1`, contributing `0/400` direct coordinates to `submission.zip`. In Stage 08, both `scripts/select_and_assemble.py` and `scripts/apply_hygiene_rules.py` import only `compute_sucos_charge_invariant` from `prep/soak.py`.
- **`E2` (`scripts/select_and_assemble.py::relax_ligand_in_soak_structure_mmff94s`):** Production RDKit C++ BFGS all-`MMFF94s` solver inside a frozen `7.0 Å` soak shell, keeping `Chain W` waters `>= 2.2 Å` under vacuum `dielModel=1`. Engine `E2` produced all `73/73` soaked complexes in `submission.zip`: `56` under Policy `(b1)` and `17` under Policy `(b2)`. See [`stages/08_assembly/README.md`](../08_assembly/README.md) for full `E1`–`E4` and Track-1 `T1` attribution plus `--soak-v2`.

## Scripts, Checkpoints, and Snakemake Rules

- **Snakemake rules:** [`workflow/rules/05_soak_and_hotspots.smk`](../../workflow/rules/05_soak_and_hotspots.smk) defines `prepare_waters_and_ensemble`, `build_mscs_hotspots`, `prepare_protomers`, and `build_soak_shells`.
- **Drivers:** [`scripts/prepare_waters_and_ensemble.py`](../../scripts/prepare_waters_and_ensemble.py), [`scripts/build_mscs_hotspots.py`](../../scripts/build_mscs_hotspots.py), [`scripts/prepare_protomers.py`](../../scripts/prepare_protomers.py), and [`scripts/build_soak_shells.py`](../../scripts/build_soak_shells.py).
- **Tracked Stage-05 checkpoints:** Thirteen files are tracked: [`data/holo_library/water_manifest_154.json`](../../data/holo_library/water_manifest_154.json), [`data/holo_library/five_state_ensemble_ablation.json`](../../data/holo_library/five_state_ensemble_ablation.json), [`data/holo_library/zicpro_mscs_hotspots.json`](../../data/holo_library/zicpro_mscs_hotspots.json), [`data/triage/protomer_pairs_175.json`](../../data/triage/protomer_pairs_175.json), [`data/triage/ring_nh_tautomers_blind400.json`](../../data/triage/ring_nh_tautomers_blind400.json), [`data/holo_library/p4322_symwall_6span_capped.pdb`](../../data/holo_library/p4322_symwall_6span_capped.pdb), and `7` soak shells in [`data/holo_library/receptors_soak_ph48/`](../../data/holo_library/receptors_soak_ph48/). Full manifests sit in [`CHECKPOINTS.md`](../../CHECKPOINTS.md) and [`data/README.md`](../../data/README.md).
- **Runtime:** `openmm` lives in `containers/physics_soak.sif` or Pixi `-e physics`, not in `-e dev`. Pass `--use-singularity` so `prepare_protomers` and `build_soak_shells` execute inside `containers/physics_soak.sif`.

## Reproduction

```bash
# Execute Stage 05 in mode=full_gpu (pass -F on a fresh clone to rebuild tracked targets;
# --use-singularity is required because openmm lives in physics_soak.sif, not pixi -e dev):
pixi run -e dev snakemake -F --cores 4 \
  --use-singularity --singularity-args "--bind $PWD" \
  data/holo_library/zicpro_mscs_hotspots.json \
  data/holo_library/receptors_soak_ph48/7H2O.pdb \
  --config mode=full_gpu
```
