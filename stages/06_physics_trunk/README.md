# Stage 06 — Track-1 Semiempirical QM Trunk (`cQM-IntCycle`) and Clean Quadrant Medoids

Stage 06 builds our Track-1 semiempirical QM trunk (`T1`) and defines the clean `P4_3 2 2` quadrant-medoid fallback receptors for Stage 08. Track 1 combines `mechanics.py::protein_field_mmff94_minimize`, `GFN2-xTB+ALPB` (Bannwarth et al., 2019; Ehlert et al., 2021), and `cQM-IntCycle`. It remains independent of all Track-2 soak engines: zero imports come from `prep/soak.py` or `cofold_utils.py`, and within `prep/` it shares only `prep/protonation.py`.

Track 1 supplies all `124/124` Policy `(c)` complexes shipped in `submission.zip`. Specifically, `122` targets lock verbatim: `103` `v8_sub1` cQM and `19` `v6`, distributed across `92` `7I9N`, `26` `7H1T`, `3` `7HOL`, and `1` `7H1J`. Two Policy `(c)` reverts join them on `7H1T` with `v8_sub1` cQM refinement: `blind_challenge_192` via the borderline split guard and `blind_challenge_372` via Hygiene Rule `(a)`. The final shipped mix is `105` cQM and `19` `v6` complexes.

Template transfer with semiempirical QM refinement excels whenever a close S1 crystallographic analogue exists; however, it hits a ceiling on novel scaffolds and fragments. Locking the `122` highest-confidence targets preserves that precision. It also focuses Track-2 co-folding on the `278` targets where template priors weaken.

## Exact `cQM-IntCycle` Formulation (`v1` vs. Opt-In `v2_physics`)

`cQM-IntCycle` is a fixed-charge, single-ligand enthalpy and implicit-solvation proxy. It is not a full binding free-energy oracle: it omits conformational entropy $-T\Delta S$, explicit water-transfer $\Delta G$, and ionic strength $\kappa$. It also carries an empirical `Tyr161` holo prior and never ranks across ligands or formal charges.

Four terms define the scoring objective.

$$
\Delta G_{\text{cQM}} = \Delta E_{\text{int}}^{\text{ALPB}}(P_{\text{bound}}^{\ast}, L_{\text{bound}}^{\ast}) + \Delta G_{\text{strain}}^{\text{lig}} + \Delta E_{\text{reorg}}^{\text{rec}} + \Delta G_{\text{rec},0}^{\text{prior}}
$$

1. **Vertical interaction energy:** Single-point `GFN2-xTB+ALPB` difference at the relaxed bound geometry $`P^{\ast}\cdot L^{\ast} - P^{\ast} - L^{\ast}`$, evaluating $`L^{\ast}`$ without MM embedding.
2. **Aqueous ligand strain:** $`\max(0,\, E_{\text{ALPB}}(L_{\text{bound}}^{\ast}) - \min(E_{\text{ALPB}}(L_{\text{bound}}^{\ast}), E_{\text{ALPB}}(L_{\text{aq,min}})))`$ (Wallace et al., 2025; Gokcan & Isayev, 2026).
3. **Inner-pocket reorganization:** $`\max(0,\, E_{\text{ALPB}}^{\text{emb}}(P_{\text{bound}}^{\ast}) - E_{\text{ALPB}}^{\text{emb}}(P_0))`$. In frozen `v1`, $`P_0`$ uses the un-minimized Amber/X-ray single-point geometry rather than a stationary xTB minimum $`P_0^{\ast}`$, which introduces clamping bias.
4. **Tyr161 microstate prior:** Empirical-Bayes `100 K` crystallographic holo log-odds regularizer, not a room-temperature apo $\Delta G_{\text{apo}}$. It assigns `0.00 kcal/mol` to compact `7H1T` (`132/178`) and `+0.63 kcal/mol` to expanded `7I9N` (`46/178`, exact $-RT\ln(46/132) = +0.6246\text{ kcal/mol}$ at `298.15 K`). That `178` count reflects the earlier Track-1 ligand-instance denominator. Later splits give `123/44` over `167` closed `P4_3 2 2` crystals (`+0.609 kcal/mol`) and `110/44` over `154` standardized WT holos. In primary screening, Ni et al. (2025) observed `39/46` (`84.8%`) S1 fragments interacting with `Tyr161`, while the challenge README distinguishes apo `8PN6` (`1.61 Å`) from closed-construct `29HN` (`1.774 Å`).

All `105` shipped `v8_sub1` targets ran in frozen `v1` using `xtb --gfn 2 --alpb water --opt crude` with `maxcycle = 35` on a `5.5 Å` pocket cutout. Cleaved peptide boundaries in `xtb_cutout.py` use single-atom H link caps at `1.01 Å` N–H and `1.09 Å` C–H. They never use ACE or NME caps. Outer-shell coordinates remain frozen under `$fix`, while six first-shell polar side chains (`A:Asp83`, `B:His51`, `B:Asp129`, `B:Ser135`, `B:Asn152`, `B:Tyr161`) carry 4-anchor harmonic restraints at `k = 25.0 kcal/(mol·Å²)`. Across all `195` residues, Track-1 `amber_prep.py` assigns `+1 HIP` to both `B:HIS51` and `B:HIS47`, distinct from Track-2 frozen replay `B:HIS51 = HID`.

| Setting | Frozen Production `v1` (Default) | Opt-In `v2_physics=True` (`cqm_obc2.py`, `cqm_cycle.py`) |
|---|---|---|
| `$constrain` prefactor | `1.0×` (`2×` effective under `xtb` `V = fc*(d - d0)^2`) | Exact `0.5×` prefactor matching `xtb 6.8.0` |
| Pocket baseline $`P_0`$ | Un-minimized Amber/X-ray single-point | Stationary xTB minimum $`P_0^{\ast}`$ with stoichiometry-safe caching |
| Outer environment | Point-charge embedding (`eps_emb = 10.0`; `14.0 Å` ASU + `8.0 Å` sym mates) | Zero-embedding QM (`use_embedding=False`) + intact full-protein and sym-mate `OBC2` (`eps_in = 1.0`, `I = 0.68 M`; Onufriev et al., 2004) |
| Boundary option | `v2_boundary=False` (atom-sliced cutoff) | `v2_boundary=True` keeps the full outer ASU and redistributes deleted boundary charge intra-residue in `xtb_cutout.py` |

## Execution Modes, Limitations, and Provenance Notes

In `mode=full_gpu`, `build_track1_physics_trunk` regenerates `results/releases/track1_physics_trunk.zip` from [`provsnap`](https://github.com/scienting/provsnap)-locked RCSB/CCD inputs inside `containers/physics_soak.sif`. It invokes [`scripts/run_track1_physics.py`](../../scripts/run_track1_physics.py) and [`src/scienting/openbind1/physics/`](../../src/scienting/openbind1/physics/). The pipeline builds `pH 4.8` Pocket-PCA Amber microstates, multi-template MCS placements, a 4-channel pharmacophore occupancy grid via `EDensityAtlas` in `se3_grid.py`, iso-pocket `GFN2-xTB+ALPB` scores, and dual-`Tyr161` `{7H1T, 7I9N}` `cQM-IntCycle` refinement. In `mode=replay`, `verify_track1_physics_trunk` directly checks the SHA-256 digest `a9272c59fc0b...` of the pinned release archive (see [`CHECKPOINTS.md`](../../CHECKPOINTS.md) and [`results/README.md`](../../results/README.md)).

Three physical and provenance caveats bound interpretation of Track 1.

- **ALPB boundary shift and salt-free continuum:** Frozen outer coordinates cancel constant baseline terms on the same cutout. Nonlinear `ALPB` Born radii and self-consistent charges still shift as ligand burial displaces continuum water. Furthermore, `xtb --alpb water` assumes zero salt ($\kappa = 0$), unlike the `I ≈ 0.65–0.70 M` mother liquor. Keeping `v1` as default (`v2_physics=False`, `v2_boundary=False`) preserves exact replay parity while `v2_physics=True` addresses these terms. Note also that `xtb_runner.py` writes `pcharge`, and unit tests exercise its optional 5-column element-symbol mode directly rather than through `PocketCutout`.
- **Archived `83231a3` vs. HEAD provenance skew:** Per [`results/audit/MODEL_PROVENANCE.json`](../../results/audit/MODEL_PROVENANCE.json), the archived `105` shipped `v8_sub1` `cQM-IntCycle` shards in `track1_physics_trunk.zip` ran at commit `83231a3` without MCS tethers (`mcs_heavy_indices=None`). Public HEAD adds optional harmonic MCS tethers via `mcs_atom_indices` alongside opt-in `v2_physics` and `v2_boundary` hardening. Exact bit-for-bit reproduction of `track1_physics_trunk.zip` therefore uses `mode=replay`.
- **Public-RCSB provenance of `blind_challenge_263`:** Across locked Track-1 targets, `121/122` come directly from clean S1 templates. Only `blind_challenge_263` initialized from a historical composite `2mFo-DFc` density atlas built solely from [`provsnap`](https://github.com/scienting/provsnap)-locked public maps: `143` ZIKV and `3` WNV. That historical map is distinct from HEAD's pharmacophore `EDensityAtlas` and uses zero withheld data.

## Clean Quadrant Medoids (Zero Banned Receptors)

Four crystal receptors remain permanently excluded across all stages.

| Receptor | Exclusion Category | Evidence |
|---|---|---|
| `7IAD` | Redundancy exclusion | Low resolution (`2.35 Å`) and high B-factor (`59.1 Å²`); `0` wwPDB protein bond, angle, planarity, or Ramachandran outliers and clean `1.2974 Å` `Tyr161.OH` shift per Stage 02, but `7I9N` and `7IA8` cover `expanded_t` at higher resolution |
| `7H22` | Dual-site outlier | Dual-site PanDDA crystal |
| `7I9Q` | Truncated chain | Missing N-terminal `B:GLY16` (`194/195` aa) and `0.44 Å` S1-floor RMSD |
| `7I9O` | Pocket distortion | `0.79 Å` S1-floor and `0.57 Å` pocket heavy-atom RMSD vs. `7H2O` |

Verified fallback orders in `QUADRANT_MEDOID_ORDER` ([`scripts/select_and_assemble.py`](../../scripts/select_and_assemble.py)) prioritize in-quadrant medoids before cross-quadrant fallbacks.

| Quadrant | Fallback Order (`QUADRANT_MEDOID_ORDER`) |
|---|---|
| `compact_t` | `7H1T -> 7H28 -> 7H2O -> 7ZLC -> 7I9N -> 7IA8` |
| `expanded_t` | `7I9N -> 7IA8 -> 7H1T -> 7H28 -> 7H2O` |
| `compact_g-` | `7H26 -> 7H1T -> 7H28 -> 7H2O` |
| `expanded_g-` | `7IA8 -> 7I9N -> 7H1T -> 7H28` |

## Scripts and Snakemake Rules

- **Snakemake rules:** [`workflow/rules/06_physics_trunk.smk`](../../workflow/rules/06_physics_trunk.smk) defines `build_track1_physics_trunk` for `mode=full_gpu` and `verify_track1_physics_trunk`.
- **Driver and package:** [`scripts/run_track1_physics.py`](../../scripts/run_track1_physics.py) backed by [`src/scienting/openbind1/physics/`](../../src/scienting/openbind1/physics/) (see [`src/README.md`](../../src/README.md)).
- **Checkpoints:** Four manifest entries track this stage: [`results/releases/track1_physics_trunk.zip`](../../results/releases/track1_physics_trunk.zip) as a `git_tracked` archive, plus `3` `generated_on_demand` entries for build scratch, telemetry, and `logs/06_physics_trunk_verified.ok`.
  Exact sizes and SHA-256 digests appear in [`CHECKPOINTS.md`](../../CHECKPOINTS.md) and [`results/README.md`](../../results/README.md).

## Reproduction

```bash
# Replay mode: verify pinned Track-1 physics trunk archive SHA-256:
pixi run -e dev snakemake --cores 1 logs/06_physics_trunk_verified.ok

# Full end-to-end mode: rebuild Track-1 physics archive from locked inputs:
pixi run -e dev snakemake --cores 8 --use-singularity --singularity-args "--bind $PWD" \
  logs/06_physics_trunk_verified.ok --config mode=full_gpu
```
