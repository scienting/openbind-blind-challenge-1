# Stage 08 — `CORE v2.2` Consensus Selection, Hybrid Receptor Assembly, and Final Submission Build

Stage 08 turns `5,560` raw Stage-07 mmCIFs into the certified `400`-PDB release in `results/releases/submission.zip`. It canonicalizes co-fold geometries, enforces cleared-tag 3D stereochemistry and `P4_3 2 2` crystal clearance, ranks poses with `CORE v2.2`, and cascades receptors through four gated policies.

## `CORE v2.2` Consensus Similarity (`scripts/select_and_assemble.py`)

Every pose first enters one common frame. Stage 08 maps each raw co-fold complex onto `7H2O.pdb` numbering (`195 aa`, `1,476` heavy atoms), then aligns pocket `CA` atoms within `4.0 Å` of the ligand by rigid Kabsch superposition.

Broster et al. (2026) showed that ensemble `k = 3` structural agreement at `d_max = 2.0 Å` discriminates pose reliability better than `ipTM` (`ROC AUC = 0.866` vs. `0.757`). `CORE v2.2` adapts that principle into a per-pose, dual-engine Gaussian KDE similarity weight at `sigma = 1.50 Å`. Selection stays invariant to ligand automorphism `Aut(G)` (`max |Aut(G)| = 12 << 512` across Blind-400) and OpenFold3 file order. File order never drives scoring. Instead, `discover_cofold_inputs` pairs each OpenFold3 `.cif` directly with its companion `confidences_aggregated.json` `chain_pair_iptm(B, C)` value, yielding `55` `sample_1` and `44` `sample_2` picks among the `99` OpenFold3 winners.

Diffusion samplers invert stereocenters often. Across all `5,560` raw CIFs, `706` poses spanning `54` targets required constrained RDKit in-frame chiral reconstruction before ranking. That repair avoids hard-projection clashes and leaves `0/400` CIP or `E/Z` errors in `submission.zip`.

Two sampling asymmetries remain in frozen production `CORE v2.2`:

- OpenBind-0 draws `5` seeds × `2` samples, whereas Protenix draws `10` independent seeds.
- Neighbor confidence weighting uses $`w_j = 0.5 + 0.5\,\text{cal\_conf}_j`$, keeping a `0.5` weight floor even at `cal_conf == 0.0`.

Surviving candidates pass a four-level filter: `in_s1`, `symwall >= 2.35 Å`, and `stereo_ok`. Each pair then receives a symmetric, bounded, non-Mercer similarity weight conditioned on `NS3:Tyr161.OH` separation $`d_{\text{OH}}(i,j)`$, with $\sigma = 1.50\text{ Å}$, $`\delta_0 = 0.40\text{ Å}`$, $`\sigma_a = 0.35\text{ Å}`$, $`g_{\text{lig}} = 1.00\text{ Å}`$, and $`s_{\text{slope}} = 0.25\text{ Å}`$:

$$
G(i,j) = \exp\!\left(-\frac{d_{\text{HA}}(i,j)^2}{2\sigma^2}\right), \qquad w_{\text{tyr}}(d_{\text{OH}}) = \exp\!\left(-\frac{1}{2}\left[\frac{\max(0,\, d_{\text{OH}} - \delta_0)}{\sigma_a}\right]^2\right)
$$

$$
s_{\text{lig}}(d_{\text{HA}}) = \frac{1}{1 + \exp\!\big(-(d_{\text{HA}} - g_{\text{lig}})/s_{\text{slope}}\big)}, \qquad K_{\text{eff}}(i,j) = G(i,j)\Big[1 - \big(1 - w_{\text{tyr}}(d_{\text{OH}})\big)\, s_{\text{lig}}(d_{\text{HA}})\Big]
$$

Note that $`K_{\text{eff}}`$ is not positive semi-definite. Both the deadzone-logistic `Tyr161` gate and the `Aut(G)` minimum-RMSD quotient yield negative eigenvalues: `λ_min = -0.1575` on a 3-pose deadzone witness and `-0.1034` on a 6-angle `-CF3` rotor. Identical ligand poses at $`d_{\text{HA}} = 0`$ stay coupled across opposite `Tyr161` rotamers, with $`\inf K_{\text{eff}} = e^4/(1+e^4) = 0.9820`$. At larger shifts, however, rotamer mismatch cleaves weight sharply. At $`d_{\text{HA}} = 1.50\text{ Å}`$ and $`d_{\text{OH}} = 1.80\text{ Å}`$, weight drops `8.37×` ($0.6065 \to 0.0725$), reaching `54.6×` at $2.00\text{ Å}$.

The eight-term ranking objective combines consensus, cross-engine support, S1 priors, confidence, and a `-0.08` chiral-rebuild penalty:

$$
\text{CORE}(i) = 1.00\,\text{core\_score}(i) + 0.40\,\text{cross\_eng}(i) + 0.30\,\text{a5\_agree}(i) + 0.20\,\text{sucos}(i) + 0.20\,\text{mscs\_norm}(i) + 0.15\,\text{ifp\_norm}(i) + 0.25\,\text{cal\_conf}(i) - 0.08\,\mathbb{I}[\text{chiral\_rebuilt}_i]
$$

All weights remain fixed a priori, with zero public-leaderboard tuning. Frozen production `CORE v2.2` carries three known caveats:

- S1 prior terms sum to `0.85` when `A5` loads and `0.55` when `A5` is absent.
- The `elif cofold_idxs:` fallback creates a latent `~0.40` `10-vs-0` / `10-vs-1` cliff, though `0/278` Blind-400 targets reach it (`n_prot in [7, 10]` and `n_of3 in [8, 10]`).
- Unfloored `mscs_norm` z-scores raw MSCS hotspot densities directly.

## Hybrid `(a)/(b1)/(b2)/(c)` Receptor Cascade

Pasting co-folded ligands onto apo `29HN` preserves local `CA`-aligned `BiSyRMSD` (`SCRMSDScorer`) while inviting steric clashes and degrading superposition-free `lDDT-PLI` (`LDDTPLIScorer`; Studer et al., 2026; Obendorf et al., 2026). Stage 08 therefore drops `29HN` completely across all `400` targets. Instead, it retains the winning pose's own induced-fit receptor whenever valid—`233/276` or `84.4%` of co-folded targets—and cascades through four gated policies:

1. **Policy `(a)` — Raw co-fold receptor (`177` targets).** This policy accepts canonicalized coordinates directly when pocket geometry, covalent integrity, crystal clearance, and strain all pass. Required gates cover all `1,476` canonical heavy atoms, `raw_27ca_pocket_rmsd_A <= 0.60 Å`, `d(A:ASP83, B:HIS51) <= 12.0 Å`, closed `NS2B:Asp83` within `1.50 Å` of reference, `PB-27`, live `gemmi` `P4_3 2 2` clearance `>= 2.35 Å` in the `pdb_000029hn.cif.gz` frame, and H-relaxed `MMFF94s` strain `<= 25.0 kcal/mol`. For protein geometry, `select_and_assemble.py` calls hardened `gates.check_protein_bond_integrity` directly after `%8.3f` PDB serialization. That gate enforces non-sulfur `[1.15, 1.65] Å` bonds, `<= 0.15 Å` intra-residue ideal deviation, Proline-aware peptide `|d_pep - ideal| <= 0.15 Å`, backbone `omega` planarity, and L-AA `CA` plus `ILE`/`THR` `CB` chirality. Pinned `base_assembly.zip` froze before post-submission hardening added the peptide, `omega`, and `CB` checks to Policy `(a)`. Stage-08 `apply_hygiene_rules.py` therefore replays against pinned `base_assembly.zip`, whereas fresh assembly on `HEAD` enforces that peptide gate directly inside Policy `(a)`.
2. **Policy `(b1)` — Tethered co-fold soak (`56` targets).** Clashes or raw strain `> 25.0 kcal/mol` trigger `E2` (`relax_ligand_in_soak_structure_mmff94s`). `E2` minimizes the ligand inside a frozen `7.0 Å` pH 4.8 shell retaining `Chain W >= 2.2 Å` and default replay `B:HIS51 = HID`. Minimization runs vacuum `MMFF94s` at `dielModel=1`, `nonBondedThresh=10.0 Å`, `k = 80.0 kcal/(mol·Å²)`, and `maxIts = 150`. A two-pass flat-bottom tether schedule (`0.20 Å` at `RMSD <= 0.25 Å`, then `0.45 Å` at `RMSD <= 0.45 Å`) executes under 6-predicate transactional rollback (`transactional_soak_relief`).
3. **Policy `(b2)` — Clean quadrant medoid (`26` raw + `17` soaked).** When a co-fold receptor fails, Stage 08 falls back to verified `P4_3 2 2` quadrant medoids: `7H1T`, `7I9N`, `7H26`, `7IA8`, `7H28`, `7H2O`, and `7ZLC` (zero banned receptors; full lists in [`stages/06_physics_trunk/README.md`](../06_physics_trunk/README.md)). Ensemble `Tyr161`/`Asp129` voting picks the quadrant (`Asp129 g-` requires `>= 0.70` vote fraction), grafting raw or applying `E2`.
4. **Policy `(c)` — Frozen Track-1 physics trunk (`124` targets).** Stage 08 retains Track-1 verbatim at `0.000000 Å` drift for all `122` locked targets while repairing `19` missing chain-`A`/`B` `TER` records. Borderline-T1 guard `blind_challenge_192` and Hygiene Rule `(a)` revert `blind_challenge_372` complete the `124` Policy `(c)` slots.

## Strain Gate and `50.0 kcal/mol` Unrelieved Ceiling

Production strain (`_compute_hrel_mmff_strain_kcal`) strips and re-adds hydrogens in the official CSV SMILES protonation state, freezes heavy atoms, and relaxes hydrogens for up to `300` steps. It then subtracts a free `MMFF94s` minimization (`maxIts = 500`) under default vacuum electrostatics (`dielModel=1`, $\varepsilon = 1.0$). Because covalent noise and vacuum electrostatics scale with heavy-atom count $N_{\text{HA}}$, a flat `25.0 kcal/mol` threshold soaks `27–36 HA` leads more often while leaving `38` small `<= 15 HA` Policy `(a)` fragments raw.

Post-soak acceptance tolerates higher residual strain, capping at `MAX_UNRELIEVED_STRAIN_KCAL = 50.0 kcal/mol`. Rollbacks occur on `5` targets in `submission.zip`: `122`, `133`, `135`, `200`, and `223`. When a soak rolls back, Stage 08 still accepts the raw Policy `(a)` or `(b2)` pose if its strain stays at or below `50.0 kcal/mol`.

## Soak Engine Attribution (`E1`–`E4` + `T1`) and Opt-In Hardening

Five minimizers live across the codebase, yet only **`E2`** directly generated soaked coordinates in `submission.zip`:

| Engine | Function & Location | Physics & Restraints | Direct `submission.zip` Attribution |
|---|---|---|---|
| **`E2`** | `scripts/select_and_assemble.py::relax_ligand_in_soak_structure_mmff94s` | RDKit BFGS all-`MMFF94s`, frozen `7.0 Å` pH 4.8 shell (`Chain W >= 2.2 Å`), vacuum `dielModel=1`, two-pass tether `0.20 -> 0.45 Å` (`k = 80.0`, `maxIts = 150`) | **All `73/73` soaked targets** (`56` `(b1)` + `17` `(b2)` soak; `13/73 > 0.25 Å`, max `0.4499 Å`, `0/73 > 0.50 Å`) |
| **`E1`** | `src/scienting/openbind1/prep/soak.py::relax_ligand_in_soak_mmff94s` | NumPy L-BFGS-B mixing `MMFF94s` + `AMBER14`/`TIP3P` LJ12-6 + $`\varepsilon_{\text{eff}}(r) = 4r + 1.44/r`$; $C^2$ `[7.5, 8.5] Å` switch, polar-H LJ floor | **`0/400` direct coordinates.** Called only by `build_fragment_merges.py` Recovery Step 4 (`select_and_assemble.py` imports only `compute_sucos_charge_invariant`) |
| **`E3`** | `scripts/cofold_utils.py::relax_ligand_in_soak_field_mmff94s` | Legacy Colab/Batch-0 inline RDKit all-`MMFF94s` (`maxIts=100`, no pH 4.8 protonation, no `inv_rmsd`) | **`0/400`.** Skipped via `--skip-inline-relax` ([`stages/07_cofolding/README.md`](../07_cofolding/README.md)) and ignored by Stage 08 |
| **`E4`** | `scripts/build_fragment_merges.py::relax_in_soak_ph48_mmff94s` | `A5` fragment-merge recovery ladder (`0.20..0.85 Å`, `k = 80..8`; see [`stages/07_cofolding/README.md`](../07_cofolding/README.md)) | **`0/400` direct wins.** Indirect `+0.30 * a5_agree` term across `71` unlocked `A5` targets (`70` non-`192`) |
| **`T1`** | `src/scienting/openbind1/physics/mechanics.py::protein_field_mmff94_minimize` | Independent Track-1 physics trunk (`B:HIS51 = HIP`; see [`stages/06_physics_trunk/README.md`](../06_physics_trunk/README.md)) | **`124/124` Policy `(c)` targets** (`105` cQM + `19` v6: `122` locked + `192` + `372`) |

In production (`soak_v2=False`), `transactional_soak_relief` evaluates six predicates: `inv1_pb`, `inv2_bond`, `inv3_vdw`, `inv4_energy`, `inv5_sb`, and `inv_rmsd`. Three scope limits apply in `submission.zip`:

- Total-energy gating via `inv4_energy` checks `energy_rel <= energy_raw + 1e-6` on supermolecule energy rather than isolated intermolecular interaction energy.
- Narrow salt-bridge coverage via `inv5_sb` tracks only ligand-`N` distances to `B:ASP129` and `A:ASP83` (`<= 3.50 -> > 3.70 Å`), omitting `B:SER135`, `B:GLY151`, `B:HIS51`, `B:TYR161`, and `B:TYR130`.
- Setting `allow_bond_repair=True` bypasses `inv2_bond`: `41/73` soaked targets stretch at least one bond by `>= 0.08 Å` (up to `0.35297 Å` on `blind_challenge_114`) yet log `inv2_bond_lt008: true`.

On the `n = 5` Batch-0 temporal crystals in [`results/poses/batch0_cofold_validation.json`](../../results/poses/batch0_cofold_validation.json), Stage-08 soaking improves `LDDT-LP` by `+0.02704` and `lDDT-PLI` by `+0.02382` over the legacy 5-state crystal-grafting baseline, not apo `29HN`. On `9RM4`, `min_vdw` rises from `0.69` to `0.7812` while `BiSyRMSD` moves from `0.9415` to `0.9718 Å`.

All post-submission hardening flags in `scripts/select_and_assemble.py` remain strictly opt-in. Default values keep canonical replay untouched:

- **Screened soak (`--soak-v2`):** Enables `dielModel=2`, `D = 4.0`, and gates Policy `(a)` on unrestrained `0.08 Å` micro-relaxed strain (`micro_conf <= 5.0 + 0.20 * N_HA`, `sp/HA <= 2.00`). It splits `inv2_bond_lt008` from `inv2_bond_repaired` so every `>= 0.08 Å` bond change must move closer to `r0`. It also checks complete-pairlist `inv4_inter_degradation` at `nonBondedThresh=100.0 Å` (`<= +2.0 kcal/mol`, or `<= +3.0 kcal/mol` when `intra_strain_relief > 50.0 kcal/mol`) and guards all seven active-site residues under `inv5` (`<= 3.30 -> > 3.60 Å` salt-bridge rule).
- **Hardened ranking (`--core-v22-hardened`):** Adds a Chow-style (Chow, 1970) self-excluded consensus floor for `r_idx > 0`, requiring `>= 2` distinct-seed neighbors within `1.25 Å` and `core_excl(sigma = 0.85 Å) >= 0.25`. It also smooths the cross-engine discontinuity with `eps_cross = 0.10` and floors `mscs_norm` at `std >= 0.50`.
- **Histidine protonation (`--his51-state {hid,hip}`):** Defaults to `"hid"` for frozen Track-2 replay while allowing `+1 HIP` on `B:HIS51` in `(b1)` soak shells to match Track-1 `amber_prep.py`.

## From Base Assembly to Final Submission (+7 Existing-Pool Refinements)

Two bounded deterministic passes refine immutable `base_assembly.zip` (`sha256: 2eeebd3e9144...`) into `submission.zip` (`sha256: 730f804fb3f5...`). They introduce zero synthetic geometry. Exactly **`393 / 400` PDBs stay byte-identical to `base_assembly.zip`**:

1. **Hygiene Rules `(a)+(b)` (`scripts/apply_hygiene_rules.py`).** Rule `(a)` reverts lone rank-19 outlier `blind_challenge_372` to Track-1, cutting crystal MCS RMSD vs. `7IAF_A1B9K` from `1.411` to `0.522 Å`. Rule `(b)` enforces `|d_pep - 1.329| <= 0.15 Å` (ceiling `1.479 Å`), swapping stretched distal peptide bonds on `blind_challenge_294` (`1.6472 Å`) and `blind_challenge_339` (`1.5905 Å`) to clean in-cluster siblings within `RULE_B_SIBLING_MAX_RMSD_A = 1.50 Å`. Realized ligand RMSDs stay tiny at `0.095 Å` and `0.148 Å`, leaving `0/400` peptide bonds above `1.479 Å`.
2. **Existing-Pool Medoid Arbitration (`scripts/build_final_release.py`).** This pass selects four clean Policy `(a)` cluster medoids already inside Stage-07 pools. Across those four targets, `cry_mcs_rmsd` in [`results/releases/submission.telemetry.json`](../../results/releases/submission.telemetry.json) drops on `blind_challenge_067` (`1.644 -> 0.826 Å`), `354` (`2.869 -> 0.667 Å`), `137` (`1.482 -> 0.971 Å`), and `356` (`1.755 -> 1.179 Å`).

Both `apply_hygiene_rules.py` and `build_final_release.py` execute the live isolated `MDAnalysis==2.11.0` official validator ([`resources/openbind_tutorial/structure_validation.py`](../../resources/openbind_tutorial/structure_validation.py)) across all `400` PDBs. `build_final_release.py` writes that audit into `mdanalysis_isolated_audit` inside [`results/releases/submission.telemetry.json`](../../results/releases/submission.telemetry.json).

Final allocation totals `124` Track-1 Policy `(c)`, `177` `Protenix-v1`, and `99` `OpenBind-0`. By policy, the split is `177 (a) + 56 (b1) + 26 (b2 raw) + 17 (b2 soak) + 124 (c)`.

## Scripts, Checkpoints, and Snakemake Rules

- **Snakemake rules:** [`workflow/rules/08_assembly.smk`](../../workflow/rules/08_assembly.smk) defines `assemble_base`, `apply_hygiene_rules`, and `build_submission`.
- **Drivers and helpers:** [`scripts/select_and_assemble.py`](../../scripts/select_and_assemble.py), [`scripts/apply_hygiene_rules.py`](../../scripts/apply_hygiene_rules.py), [`scripts/build_final_release.py`](../../scripts/build_final_release.py), and [`scripts/cofold_utils.py`](../../scripts/cofold_utils.py).
- **Checkpoints (`6` manifest entries):** Three `git_tracked` checkpoints—[`results/releases/submission.zip`](../../results/releases/submission.zip), [`results/releases/submission.telemetry.json`](../../results/releases/submission.telemetry.json), and [`results/releases/base_assembly.telemetry.json`](../../results/releases/base_assembly.telemetry.json)—plus `results/releases/base_assembly.zip` (`release_asset`) and two `generated_on_demand` replay intermediates (`hygiene_rules_ab.zip`, `hygiene_rules_ab_summary.json`). Full digests appear in [`CHECKPOINTS.md`](../../CHECKPOINTS.md) and [`results/README.md`](../../results/README.md).

## Reproduction

```bash
# Replay Stage-08 hygiene and final submission build (~25 min on 12 cores):
pixi run -e dev snakemake --cores 12 results/releases/submission.zip
```
