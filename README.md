# OpenBind Blind Challenge 1 — ZIKV NS2B–NS3 Protease Structure Prediction

[![Code License: Apache-2.0](https://img.shields.io/badge/Code-Apache--2.0-blue.svg)](LICENSE)
[![Data & Docs License: CC-BY-4.0](https://img.shields.io/badge/Data%20%26%20Docs-CC--BY--4.0-lightgrey.svg)](LICENSE-DATA)
[![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB.svg)](pyproject.toml)
[![Snakemake](https://img.shields.io/badge/Workflow-Snakemake-1A8E5F.svg)](workflow/Snakefile)
[![PoseBusters 400/400](https://img.shields.io/badge/PoseBusters%20v0.6.5-400%2F400-brightgreen.svg)](results/SUBMISSION_CERTIFICATION.md)

This repository holds the reproducible codebase, [Snakemake](https://snakemake.readthedocs.io/) workflow, verification gates, pre-registered risk manifests, and curated data for [Scienting](https://scient.ing/)'s final submission (`S10`, [`results/releases/submission.zip`](results/releases/submission.zip)) to [OpenBind Blind Challenge 1](https://huggingface.co/spaces/openadmet/openbind-blind-challenge-1).
The benchmark evaluated 400 blinded ligands soaked into closed Zika virus NS2B–NS3 protease (`cZiPro`).
Across all 400 compounds in the official [December 18, 2026 standings](https://openbind.uk/news/wrapping-up-the-first-openbind-blind-challenge-the-final-zika-ns2b-ns3-leaderboard/), `S10` finished at 72.50% success (290/400, Rank 18/51 eligible teams, Tier 4).
Live Public-200 reached 73.0% (146/200), implying 72.0% (144/200) on the more novel Hidden-200 half.
Every complex passed PoseBusters v0.6.5 (400/400).
Here, we document the physics-first architecture, empirical insights, falsification controls, repository layout, and reproduction commands using the public [OpenADMET](https://openadmet.org/) / [OpenBind](https://openbind.uk/) challenge [dataset](https://huggingface.co/datasets/openadmet/openbind-blind-challenge-1).
For the full scientific essay, derivations, interactive Mol\* viewers, archival PDF/A-2b edition, and publication figures, see our companion [Model Report](https://research.scient.ing/artifacts/openbind-blind-challenge-1-model-report/) (*Reading the Crystal First: Five Days in OpenBind Blind Challenge 1*).
That report consumes this repository via `results/audit/`, `results/releases/`, and [`references.bib`](references.bib).

## Final Results and Baseline Comparison

Final Blind-400 standings come from the [December 18, 2026 OpenBind announcement](https://openbind.uk/news/wrapping-up-the-first-openbind-blind-challenge-the-final-zika-ns2b-ns3-leaderboard/) and are archived alongside live Public-200 metrics in [`results/audit/submission_leaderboard.json`](results/audit/submission_leaderboard.json).
Iterative `S1`–`S10` progression comes from the live Public-200 split, while full all-400 continuous averages (`BiSyRMSD = 1.6013 Å`, `lDDT-PLI = 0.8551`, `LDDT-LP = 0.9800`) are archived in [`results/audit/submission_leaderboard.json`](results/audit/submission_leaderboard.json) and derived coordinate-free post-mortem analytics live in `data/processed/postmortem_*.parquet` and [`results/audit/postmortem_summary.json`](results/audit/postmortem_summary.json) (raw unblinded crystal coordinates stay gitignored locally).
Binary pose success requires `BiSyRMSD < 1.5 Å`, `lDDT-PLI > 0.80`, 27/27 PoseBusters v0.6.5 pass, and exact ligand stereochemistry.
`LDDT-LP` serves strictly as an auxiliary pocket diagnostic.

| Metric | Final Certified Submission (`S10`, `results/releases/submission.zip`) |
|---|---|
| **Final Blind-400 Success Rate (Dec 18, 2026)** | **72.50% (290/400)** (1σ SE = 2.23 pp; 95% Wilson [67.93%, 76.65%]; Clopper-Pearson [67.84%, 76.82%]) |
| **Final Blind-400 Standing** | **Rank 18/51 eligible teams** (18/56 with 5 baselines; **Tier 4**, statistically tied `CLD = g,h,i,j` across ranks 9–25; Tier 1 winner `stardust` reached 83.25%, 333/400) |
| **Pure-Physics Trunk (`S5`, All-400, 0 GPUs)** | **67.00% (268/400)** (Rank 25/56 excl. `scient.ing`; `400/400` PB-27 verified; `+6.75 pp` over `OpenBind-0`; `S10` adds **`+22` hits / `+5.50 pp`**, McNemar `p = 0.0054`, oracle `S5\|S10 = 308/400` at Rank 8/56) |
| **Implied Hidden-200 Success Rate** | **72.0% (144/200)** (Clopper-Pearson [65.23%, 78.10%]; `+9.5 pp` / `+19` hits over `S5`'s `62.5%`, and `-1.0 pp` vs. live Public-200 vs. `-1.9 pp` field mean) |
| **Live Public-200 Success Rate (`S10` vs. `S5`)** | **73.0% (146/200)** (Rank 17/97 live; `S5` pure physics hit 71.5% / 143/200, `+39.5 pp` over Day-1 apo `S1` at 32.0%) |
| **Mean `BiSyRMSD` (All-400 / Public-200)** | **1.6013 ± 0.1079 Å** (`292/400 < 1.5 Å`; local paired `1.6033` vs. `S5` `1.8939 Å`, `-0.291 Å`; Public-200 `1.5286 Å`) |
| **Mean `lDDT-PLI` (All-400 / Public-200)** | **0.8551 ± 0.0105** (`#14/56`; `314/400 > 0.80`; `+0.0405` vs. `S5` at `0.8146`; Public-200 `0.8586`) |
| **Mean `LDDT-LP` (All-400 / Public-200, aux)** | **0.9800 ± 0.0011** (**`#5/56` overall**; `+0.0035` vs. `S5` at `0.9765`; Public-200 `0.9803`; outside binary success) |
| **Prospective Risk Triage (`2.0 Å`, 0-LB)** | **AUROC 0.840** (95% Murcko CI [0.782, 0.887]; Track-1 **0.938**; Track-2 0.823; `BSS = 0.291`; `ECE = 0.075`) |
| **[PoseBusters](https://github.com/maabuu/posebusters) (`redock`) & Stereo** | **400/400 offline (`S10` & `S5`) & 200/200 live (0/400 CIP or *E*/*Z* inversions)** |
| **Archive SHA-256** | `730f804fb3f5...` (11,903,553 bytes) |

Across all 400 compounds, `S10` (72.50%) beats every official organizer baseline by double digits; however, baseline training cutoffs and sampling budgets differ sharply.
Against `OpenBind-0` (60.25%, 241/400, Rank 28/56, identical 2025-06-30 cutoff), `S10` leads by +12.25 pp (+49 complexes).
`AlphaFold 3` (50.00%, 2021-09-30 cutoff, 7/154 closed `P4_3 2 2` holos) and `Boltz-2` (28.75%, 2023-06-01 cutoff, 14/154 holos) ran five samples with minimal ZIKV exposure.
Docking baselines `gnina` (42.75%) and `smina` (23.25%) trailed further without co-folded pocket adaptation.
Stereochemical gating mattered directly at final scoring.
Adding explicit ligand stereochemistry checks between the interim and final leaderboards cut standalone `OpenBind-0` by -4.75 pp (65.00% to 60.25%) and `AlphaFold 3` by -4.25 pp (54.25% to 50.00%).
Our IUPAC-2013 CIP and *E*/*Z* gate (0/400 inversions) insulated `S10` completely.
Live and full standings agreed closely across all 56 final entries (Spearman ρ = 0.98).
Holding 72.0% on Hidden-200 (-1.0 pp vs. -1.9 pp field mean) indicates minimal overfitting across our nine live branch queries.

Inspect [`CHECKPOINTS.md`](CHECKPOINTS.md) and [`results/audit/checkpoint_manifest.json`](results/audit/checkpoint_manifest.json) for the Stage 01–10 cryptographic catalog.
Read [`results/SUBMISSION_CERTIFICATION.md`](results/SUBMISSION_CERTIFICATION.md) for the 400/400 offline structural certification and Stage-08 +7 refinement audit.

## Approach and Core Insights

Physics extrapolates; machine learning rarely does.
Statistical co-folders interpolate remarkably well inside their training distribution, yet break physical constraints once chemistry, protonation, or crystal packing shifts out of distribution.
Blind-400 complexes come from soaking ligands into preformed `P4_3 2 2` crystals averaging 1.80 ± 0.34 Å resolution across 167 depositions, not aqueous co-crystallization at pH 7.4.
Enforcing those crystallographic and physical-chemistry boundaries before touching a GPU drove almost the entire accuracy gain in this campaign.

### Reading the `P4_3 2 2` Crystal First (Stages 02–05)

Before placing a single pose, we mapped where soaked ligands can physically diffuse through the crystal lattice.
Periodic 26-connected percolation on `7H2O` ([`results/molstar/channels/solvent_channels_summary.json`](results/molstar/channels/solvent_channels_summary.json)) reveals an 11.3 Å soaking highway in the *a*–*b* plane narrowing to a 7.1 Å orthosteric aperture, with a 6.1 Å *c*-axis pinch-off.
Across the asymmetric unit, 58 of 195 residues (29.7%) contact 9 symmetry mates within 4.5 Å, sealing off both the open `Ala125` (`8RS6`) and `Trp50/Lys54` (`7IB0`) sites at 0.0 Å access.
Inside the active cleft itself, 15.29% of experimental ligands sit within 4.0 Å of neighboring crystal copies.
Enforcing live >= 2.35 Å `P4_3 2 2` clearance prevented every unit-cell clash across filtering, soaking, and certification (0/400 violations; tightest 2.723 Å).

Buffer chemistry proved just as constraining.
Every pH-annotated entry across the 167 closed `P4_3 2 2` depositions (163/163) was soaked in acidic mother liquor containing 20% v/v DMSO.
Specifically, 146 sitting-drop XChem crystals sat at pH 4.8 and 17 hanging-drop crystals sat at pH 4.6–4.7.
Zero sat at pH 7.4.
Ordered cleft DMSO persists in 78/146 sitting-drop crystals (53.4%; 78/167 overall), supplying 131 experimental `MSCS` pharmacophore hotspots with zero blinded leakage.
Most ligands stay cationic at either pH.
Under our frozen pH 4.8 rules, 351/400 ligands carry positive charge, while 34/400 shift across pH (25 basic heteroaromatics plus 10 carboxylic acids, minus 1 overlap).
Note that ZIKV lacks a direct triad NMR titration, and constant-pH MD still allows coupled `B:Asp75` and neutral-`B:His51` ambiguity.
We ran no powered pH 4.8 vs. 7.4 ablation.
Thus, pH 4.8 stands strictly as a verified crystallographic boundary condition.

Standardizing 243 public structures down to 154 closed WT `P4_3 2 2` holos (195 aa, 1,476 heavy atoms) exposes a crisp pocket manifold.
The catalytic triad moves by only 0.205 Å.
By contrast, `B:Tyr161` splits across an empty gap into 71.4% compact (`7H1T`) and 28.6% expanded (`7I9N`, 1.82 Å) basins.
Simultaneously, `B:Asp129` populates 75.3% *t* and 24.0% *g*⁻ rotamers alongside localized `B:Lys157–Gly159` β-hairpin shifts.
In other words, the active site switches across four discrete microstates rather than a featureless continuum.
Switching from Day-1 apo `29HN` docking (`S1`, 32.0%) to closed-holo physics with bimodal `B:Tyr161`, symmetry walls, and pH 4.8 lifted `S2` by +25.0 pp to 57.0%.

### Dual-Track Hybrid Architecture: Pure Physics (`S5`) vs. Co-Folding (`S10`)

Pure non-ML crystallographic physics and semiempirical QM carried our frozen `S5` trunk to 71.5% on Public-200 (143/200, Rank 21/93), with zero neural weights, zero MLIPs, and zero GPUs.
That physics trunk already sat +12.0 pp ahead of standalone `OpenBind-0` on the live split (59.5%).
A 2D+3D pose-cliff triage (0.909 compound and 0.837 scaffold LOO AUROC on `ZIKV-Bench-142`) then partitioned Blind-400 so diffusion variance could not degrade well-sampled crystal basins.
We coordinate-locked 122 high-confidence close analogs onto `S5` (Track 1) and routed the remaining 278 targets to dual-engine co-folding (Track 2).

Track 1 executes five deterministic stages covering ring-complete `MCS`/Morgan template search, pH 4.8 `ETKDGv3` with chiral and sp³ planarity guards, and protein-field `MMFF94s` tail sweeps inside the >= 2.35 Å wall.
Iso-pocket [`GFN2-xTB+ALPB`](https://github.com/grimme-lab/xtb) scoring then feeds dual-`B:Tyr161` `cQM-IntCycle` over `7H1T` and `7I9N` (`B:HIS51 = HIP`, +1) for leads with >= 18 heavy atoms and `cov >= 0.80`.
All 124 shipped Policy `(c)` complexes come verbatim from `S5`.
They split into 105 `cQM-IntCycle` `v8_sub1` and 19 baseline `v6` poses: 122 locked at 0.000 Å drift plus two reverts (`blind_challenge_192` and `blind_challenge_372`).
Direct clean S1 templates initialized 121 locked targets, whereas `blind_challenge_263` initialized from a public-RCSB composite 2mFo-DFc density atlas.

Track 2 runs un-fine-tuned, template-free, pocket-guidance-free [`Protenix-v1`](https://github.com/bytedance/Protenix) and [`OpenBind-0`](https://github.com/aqlaboratory/openfold-3) on the 195-aa core with offline SHA-256-locked MSAs.
Ten `Protenix-v1` seeds and five 2-sample `OpenBind-0` seeds produce 5,560 raw mmCIFs.
Constrained in-frame RDKit chiral reconstruction repaired 706 diffusion-inverted stereocenters across 54 targets, yielding 19 rebuilt winners in `S10`.
Raw `chain_pair_iptm(B, C)` breaks across engines.
On fragments, `Protenix-v1` hits median 0.9602 versus 0.7750 for `OpenBind-0` (`KS = 0.9673`).
Stage 08 therefore rescales confidence by engine and size before ranking pools with fixed a priori `CORE v2.2` consensus, adapted from [Broster et al., 2026](https://arxiv.org/abs/2611.27058).
`CORE v2.2` pairs an `Aut(G)`-invariant Gaussian ligand kernel (`σ = 1.50 Å`) with a logistic-gated `B:Tyr161.OH` deadzone factor.
Essentially, agreeing ligands ignore benign side-chain jitter (`[0.982, 1.000]` coupling at `d_HA = 0`), while conflicting basins decouple 8.37× to 54.6×.
Final Track-2 winners split 177 `Protenix-v1` and 99 `OpenBind-0` across Hybrid `(a)` raw co-fold (177), `(b1)` tethered `E2` `MMFF94s` soak (56), and `(b2)` clean quadrant medoids (26 raw and 17 soaked).
Overall, 233/276 Track-2 targets (84.4%) retain induced-fit co-folded pockets, and all 73 soaked complexes run `E2` with `B:HIS51 = HID` in frozen replay.

Direct unblinded evaluation of `S10` against frozen pure-physics `S5` ([`results/releases/track1_physics_trunk.zip`](results/releases/track1_physics_trunk.zip), `400/400` `PB-27` verified) clarifies what co-folding actually added across all 400 complexes.
While live Public-200 showed only `+1.5 pp` (`143 -> 146/200`), unblinded Blind-400 reveals a statistically significant **`+22`-complex (`+5.50 pp`, Murcko-clustered 95% CI `[+2.15, +10.24] pp`)** lift (`268 -> 290/400`, `40` rescued vs. `18` regressed, exact McNemar `p = 0.0054`), with **`+19` of the `+22` net hits coming from the more novel Hidden-200 split (`62.5% -> 72.0%`, `+9.5 pp`)**.
Continuous geometry and native 3D interaction recovery improved across the board: `BiSyRMSD` tightened from `1.894` to `1.603 Å`, `lDDT-PLI` rose from `0.8146` to `0.8551`, `LDDT-LP` rose from `0.9765` to `0.9800`, and chemically typed pH 4.8 3D interaction fingerprint (`PLIF`) micro-F1 climbed from `0.784` to `0.817` (`Track-2` `B:Asp129` salt-bridge F1 `0.500 -> 0.677`, `B:Tyr161` π-stack recall `91.7% -> 99.2%`).
Auditing all `5,560` raw Track-2 mmCIFs with full PoseBusters `v0.6.5` `PB-27` certification ([`results/audit/cofold_pool_posebusters.json`](results/audit/cofold_pool_posebusters.json), `4,656/5,560` pass) separates sampling from ranking and post-processing causality.
Across the `276` Track-2 targets (`S10` `182/276`), `CORE v2.2` outperforms every single-feature selector (`+32` hits over unfiltered top-1 raw `lig_iptm` evaluated under official PB-27+stereo criteria at `150/276`, `p = 9.1 × 10⁻⁶`; `+40` over calibrated `cal_conf`; `+52` over `ranking_score`), yet `41/94` Track-2 misses (`43.6%`) remain ranking failures inside a `217/276` official PB-27 (`218/276` geom+stereo; `227/276` geometry-only) 20-pose oracle ceiling (`323/400` PB-27 / `324/400` geom+stereo / `335/400` geometry-only combined with locked `S5`, and `337/400` PB-27 / `337/400` geom+stereo / `340/400` geometry-only `S5|20-pose`).
Exact raw-CIF-to-shipped pairing (`248/276` winner CIFs pass raw `PB-27`) proves Stage-08 post-processing achieved `+17` symmetric official rescues with `0` regressions (`165 -> 182/276`, `p = 1.5 × 10⁻⁵`): chiral reconstruction rescued `14/19` rebuilt winners (`0` regressed, `p = 0.00012`), whereas `E2` vacuum `MMFF94s` soaking rescued `2` PB-27-failing non-rebuilt poses (`31 -> 33/68`, `p = 0.50`) while staying geometry-neutral (`0` rescued / `0` regressed on geometry+stereo alone, mean `ΔBiSyRMSD = +0.020 Å`), confirming selection bias rather than active soak damage.
Finally, unblinded audits of two heuristic interventions validate Stage-10 conservatism: the `81` `A5` two-fragment merges hit `32/81` (`39.5%`) and rescued `0/81` `S10` misses, while Stage-08's `+7` surgical patches vs. `base_assembly.zip` (`292/400`) preserved all `3/3` Hygiene Rule `(a)/(b)` hits (`blind_challenge_372` improved `-0.423 Å`) but lost `-2` net hits on manual crystal-medoid overrides (`blind_challenge_067` and `354`).
Across all 400 blinded ligands, 73.8% (295/400) of final `S10` poses remain within 1.5 Å of `S5`, rising to 86.2% (100/116, median 0.90 Å) on unlocked high-coverage leads.
Genuine pose switches (> 2.0 Å, 76/276 Track-2 targets) concentrate sharply in fragments (71.4%) and novel leads (68.8%).
Global 195-aa backbones stay crystallographic at 0.268 Å median RMSD; co-folding instead adapts `B:Tyr161` (100/276, 36.2%), `B:Asp129` (60/276, 21.7%), and the `B:Lys157–Gly159` β-hairpin (131/276 > 0.75 Å).

One methodological boundary separates the model report from this codebase.
Between `S3` (69.5%) and `S5` (71.5%), we pushed pure physics via a 2-hop virtual-crystal Potts MRF.
That graph paired `OT-SplitMCS` stitching and 8-channel signed anti-density unaries across 3,893 edges linking 205 clamped anchors and 131 latent leads.
Discrete message passing hit a hard physical wall.
Static-pocket re-weighting could not synthesize induced-fit shifts or de novo poses for disconnected scaffolds and <= 15 HA fragments.
Because 0/400 final `S10` poses retain Potts-MRF coordinates, that module is intentionally omitted from this public `S10` reproduction repository.

No proprietary data entered this workflow.
We fine-tuned zero co-folding weights.
Opt-in post-submission hardening flags (`--soak-v2`, `--core-v22-hardened`, `--his51-state hip`, `v2_physics=True`) stay disabled by default; see [`stages/08_assembly/README.md`](stages/08_assembly/README.md) for `E1`–`E4` plus `T1` attribution and the post-freeze Policy `(a)` peptide-gate boundary.

### Falsification Controls and Codebase Verification

Nearly every guardrail in `S10` exists because an intuitive shortcut failed controlled live or local falsification.
First, swapping 29 poses onto relaxed apo-soaked receptors (`S4`) cut Public-200 accuracy by -1.0 pp (69.5% to 68.5%).
Second, stacking continuum solvation onto rigid-receptor charge-aware MLIPs (`AIMNet2-wB97M`, `AIMNet2-B973c`, `OrbMol-v2`) improved top-1 accuracy in 0/6 paired controls across four benchmarks (-2.0 to -21.1 pp; individual McNemar `p > 0.05`).
On 91 cross-docked `ZIKV-Bench-142` leads, `OrbMol-v2 + GBNeck2` fell to 9.9% versus 26.4% for AutoDock Vina (exact McNemar `p = 0.0041`).
Third, global leave-one-out `LDDT-LP` medoid sorting (`S7`, -1.0 pp and -0.00345 `LDDT-LP`) elevated four outlier crystals (`7I9O`, `7I9Q`, `7H22`, and low-resolution redundancy exclusion `7IAD`), all now permanently banned.
We also refused to cherry-pick partial `S8` (74.0%, 188/278 co-folded) over complete `S10` (73.0%).
That -2/200 swing sat inside our pre-logged binomial noise band (`P(Δ <= 0) = 31.8%–40.6%`) while every continuous metric improved.

Our pre-close survey of 41 early public model reports (37 teams plus 4 baselines before final tallying of 51 teams) shows where these gates diverge from common practice.
Note that omission in brief closed-code cards does not prove non-use.
Zero of those 41 reports documented direct semiempirical QM (`GFN2-xTB+ALPB`), and zero documented gating protein covalent, Proline-aware peptide, `omega`, or `ILE`/`THR` `CB` geometry after `%8.3f` PDB rounding.
Zero surveyed co-folding reports documented live periodic `P4_3 2 2` clearance (>= 2.35 Å) or auditing pH 4.6–4.8 buffers, catalytic `B:His51`, and 131 cleft DMSO hotspots.
Among docking and preparation reports, only `avogadro-labs` documented checking symmetry mates and `j3slp` documented protonating ligands at pH 4.8.

Every shipped PDB clears seven independent structural gates, verified end-to-end in Stage 09.
Those gates enforce `PB-27` plus dual-topology bonding, isolated [MDAnalysis](https://www.mdanalysis.org/) 2.11.0 validation, and recomputed IUPAC-2013 CIP and *E*/*Z* stereochemistry.
Every complex also clears Proline-aware peptide (`|d_pep - ideal| <= 0.15 Å`, max 1.4741 Å), `omega`, and `ILE`/`THR` `CB` checks, live `gemmi` `P4_3 2 2` clearance, zero banned receptors, and flat archive hygiene.
Local scoring matches [OpenStructure](https://openstructure.org/) 2.12.0 tightly.
Maximum drift stays within 2.90 × 10⁻⁶ Å on `BiSyRMSD` and 4.74 × 10⁻⁷ on `lDDT-PLI`.
Stage 10 adds opt-in `GATE-001` falsification and `sys.addaudithook`-guarded prospective risk triage reaching `AUROC = 0.902` (Phipson–Smyth permutation `p < 0.001`, `BSS = 0.418`, `ECE = 0.056`) under `ZIKV-Bench-142` scaffold-grouped cross-validation.

## Pipeline Stages

Each conceptual stage (01 through 10) maps one-to-one between [`workflow/rules/`](workflow/rules/) and [`stages/`](stages/README.md).

| Stage | Scope | Snakemake Rules | Documentation |
|---|---|---|---|
| **01** | [`provsnap`](https://github.com/scienting/provsnap) input acquisition, `7H2O` bootstrap, and `195-aa` MSA verification | [`workflow/rules/01_data.smk`](workflow/rules/01_data.smk) | [`stages/01_data/README.md`](stages/01_data/README.md) |
| **02** | Native-frame structure/density/solvent-channel/SASA/RMSF analysis and styled [Mol\*](https://molstar.org/) `.mvsx` scenes | [`workflow/rules/02_structure_analysis.smk`](workflow/rules/02_structure_analysis.smk) | [`stages/02_structure_analysis/README.md`](stages/02_structure_analysis/README.md) |
| **03** | mmCIF categorization, `154`-structure `P4_3 2 2` holo library, and `ZIKV-Bench-142` | [`workflow/rules/03_holo_library.smk`](workflow/rules/03_holo_library.smk) | [`stages/03_holo_library/README.md`](stages/03_holo_library/README.md) |
| **04** | Blind-400 S1 chemical triage, zero-leakage splits, receptor map, and ligand prep audit | [`workflow/rules/04_triage_and_splits.smk`](workflow/rules/04_triage_and_splits.smk) | [`stages/04_triage_and_splits/README.md`](stages/04_triage_and_splits/README.md) |
| **05** | Conserved water manifest, `131`-DMSO MSCS hotspots, `pH 4.8` protomers, and soak shells | [`workflow/rules/05_soak_and_hotspots.smk`](workflow/rules/05_soak_and_hotspots.smk) | [`stages/05_soak_and_hotspots/README.md`](stages/05_soak_and_hotspots/README.md) |
| **06** | Track-1 semiempirical QM end-point trunk (`cQM-IntCycle`) and clean quadrant medoids | [`workflow/rules/06_physics_trunk.smk`](workflow/rules/06_physics_trunk.smk) | [`stages/06_physics_trunk/README.md`](stages/06_physics_trunk/README.md) |
| **07** | Dual-engine template-free co-folding (`5,560` CIFs) and A5 fragment merges | [`workflow/rules/07_cofolding.smk`](workflow/rules/07_cofolding.smk) | [`stages/07_cofolding/README.md`](stages/07_cofolding/README.md) |
| **08** | `CORE v2.2` consensus, Hybrid `(a)/(b1)/(b2)/(c)`, hygiene rules, and submission build | [`workflow/rules/08_assembly.smk`](workflow/rules/08_assembly.smk) | [`stages/08_assembly/README.md`](stages/08_assembly/README.md) |
| **09** | Archive certification ledger (`PB-27`, isolated [MDAnalysis](https://www.mdanalysis.org/)), `pytest`, `ruff`, `mypy` | [`workflow/rules/09_verification.smk`](workflow/rules/09_verification.smk) | [`stages/09_verification/README.md`](stages/09_verification/README.md) |
| **10** | Opt-in diagnostics: `GATE-001` Stage-0 falsification, soft `pocket_prior`, zero-leaderboard risk triage ([GNINA](https://github.com/gnina/gnina) in `-e gnina-audit`), and `11`-Parquet unblinded post-mortem suite | [`workflow/rules/10_audits.smk`](workflow/rules/10_audits.smk) | [`stages/10_audits/README.md`](stages/10_audits/README.md) |

## Quickstart Verification and Reproduction

### Local Code, Parity, and Provenance Check (< 1 min, Zero Containers Required)

Install the locked [Pixi](https://pixi.prefix.dev/) `dev` environment ([`pixi.toml`](pixi.toml), [`pixi.lock`](pixi.lock)).
Run static checks (`ruff`, strict `mypy`), all 226 `pytest` items (including OpenStructure 2.12.0 parity), offline MSA verification, and the 479-entry checkpoint manifest audit (~40–45 s total after installation):

```bash
pixi install --locked -e dev
pixi run -e dev check-all
pixi run -e dev verify-provenance
pixi run -e dev python scripts/build_checkpoint_manifest.py --check
```

The Snakemake workflow supports two explicit modes in [`config/workflow.yaml`](config/workflow.yaml).
Without `--use-singularity`, `mode=replay` and all `core_cpu` rules run locally inside Pixi `dev`.
Full end-to-end `mode=full_gpu` runs require `--use-singularity` across all three [Apptainer](https://apptainer.org/) images (`core_cpu.sif`, `physics_soak.sif`, `cofold.sif`), because `-e dev` omits `openmm`/`ambertools`/`xtb` and Stage 07 needs isolated Python 3.12 engine environments (see [`containers/README.md`](containers/README.md)).

### Mode 1: Byte-Exact CPU Replay (`mode=replay`, Default)

Replay uses 6 external co-folding chunk tarballs from GitHub Releases (256.81 MB, 256,809,583 bytes; [`results/cofold_chunks/SHA256SUMS.txt`](results/cofold_chunks/SHA256SUMS.txt)).
The 400-target Track-1 trunk ([`results/releases/track1_physics_trunk.zip`](results/releases/track1_physics_trunk.zip), `sha256: a9272c59fc0b...`, 12.28 MB) is already tracked directly in Git alongside [`results/releases/submission.zip`](results/releases/submission.zip).
Place those six tarballs at the paths listed in [`CHECKPOINTS.md`](CHECKPOINTS.md), then run locally or inside `containers/core_cpu.sif`:

```bash
pixi run -e dev snakemake -n --cores 12  # Dry-run DAG
pixi run -e dev replay  # Local Pixi CPU replay
# Or containerized replay (see containers/README.md to build core_cpu.sif):
pixi run -e dev snakemake --cores 12 --use-singularity --singularity-args "--bind $PWD"
```

One post-freeze boundary applies on `HEAD`.
Pinned `base_assembly.zip` (`2eeebd3e...`) froze before post-submission hardening unconditionally added Proline-aware peptide checks inside Policy `(a)`.
See [`WALKTHROUGH.md`](WALKTHROUGH.md) and [`stages/08_assembly/README.md`](stages/08_assembly/README.md) for byte-exact replay instructions against pinned `base_assembly.zip`.

### Mode 2: Full End-to-End GPU Reproduction (`mode=full_gpu`)

Full reproduction fetches all 955 raw files (~246 MB) from [`provsnap`](https://github.com/scienting/provsnap) lockfiles, rebuilds Stages 02–05, and regenerates the 400-target `track1_physics_trunk.zip` via `GFN2-xTB+ALPB`.
It then executes all six GPU co-folding chunks (5,560 mmCIFs), runs generalized Stage-08 assembly, and certifies every output.
Mount unmodified public Stage-07 weights at `/weights` (layout and precision notes in [`containers/README.md`](containers/README.md)):

```bash
pixi run -e dev snakemake --cores 12 --resources gpu=1 --use-singularity \
  --singularity-args "--nv --bind $PWD,/path/to/public_weights:/weights" \
  --config mode=full_gpu
```

There are some boundaries prevent bit-for-bit identity under `mode=full_gpu`.
First, GPU diffusion is non-deterministic, and `protenix==2.0.0` exhibits batch-order RNG coupling ([Issue `#380`](https://github.com/bytedance/Protenix/issues/380); [`stages/07_cofolding/README.md`](stages/07_cofolding/README.md)).
Second, Track-1 `83231a3` vs. `HEAD` (`mcs_atom_indices`) provenance differs ([`stages/06_physics_trunk/README.md`](stages/06_physics_trunk/README.md)).
Third, post-freeze Policy `(a)` peptide hardening shifts fresh base-assembly rebuilds.
Exact bit-for-bit verification of frozen releases therefore uses `mode=replay`.

## Repository Layout

### Directories

| Directory | Contents |
|---|---|
| `config/` | Master Snakemake config ([`workflow.yaml`](config/workflow.yaml)), Mol\* styling palette ([`molstar_style.yaml`](config/molstar_style.yaml)), and opt-in Stage-0 audit config ([`stage0_gate.yaml`](config/stage0_gate.yaml)). |
| [`containers/`](containers/README.md) | Dual Apptainer (`.def`) and Docker (`Dockerfile.*`) build recipes plus `/weights` mount guide. |
| [`data/`](data/README.md) | [`provsnap`](https://github.com/scienting/provsnap) lockfiles, `195-aa` offline `.a3m` MSA caches, standardized `P4_3 2 2` holo library, Blind-400 triage tables, `ZIKV-Bench-142` parity fixtures, and data licensing table. |
| [`resources/`](resources/openbind_tutorial/README.md) | Vendored verbatim OpenADMET / OpenBind official submission validator ([`structure_validation.py`](resources/openbind_tutorial/structure_validation.py)). |
| [`results/`](results/README.md) | Certification ([`SUBMISSION_CERTIFICATION.md`](results/SUBMISSION_CERTIFICATION.md)), audit JSONs ([`checkpoint_manifest.json`](results/audit/checkpoint_manifest.json), [`submission_leaderboard.json`](results/audit/submission_leaderboard.json), [`MODEL_PROVENANCE.json`](results/audit/MODEL_PROVENANCE.json)), co-folding metadata, and tracked [`submission.zip`](results/releases/submission.zip) + [`track1_physics_trunk.zip`](results/releases/track1_physics_trunk.zip) + telemetry ([`submission.telemetry.json`](results/releases/submission.telemetry.json), [`base_assembly.telemetry.json`](results/releases/base_assembly.telemetry.json)). |
| [`scripts/`](scripts/README.md) | Index of all `37` tracked scripts (`31` Snakemake rule drivers, `4` standalone CLIs, `2` shared helper modules). |
| [`src/`](src/README.md) | Architecture map of all `100` Python modules in `src/scienting/openbind1/` (`6` root modules + `8` subpackages). |
| [`stages/`](stages/README.md) | Stage `01`–`10` index and audited per-stage technical documentation (`01_data` through `10_audits`). |
| [`tests/`](stages/09_verification/README.md#automated-test-suite-tests-25-modules) | Deterministic `pytest` suite (`25` modules, `226` items) covering OpenStructure parity, structural gates, split leakage, pre-submission invariants, prospective risk triage, and unblinded post-mortem analytics. |
| `workflow/` | Top-level [`Snakefile`](workflow/Snakefile) and modular stage rules under [`workflow/rules/`](workflow/rules/). |

### Key Root Files

| File | Role |
|---|---|
| [`WALKTHROUGH.md`](WALKTHROUGH.md) | End-to-end execution guide across Stages `01` through `10`. |
| [`CHECKPOINTS.md`](CHECKPOINTS.md) | Master catalog of all `479` checkpoints (`449` `git_tracked` = `41.46 MB`, `7` `release_asset` = `268.71 MB`, `23` `generated_on_demand`). |
| [`pyproject.toml`](pyproject.toml), [`pixi.toml`](pixi.toml), [`pixi.lock`](pixi.lock) | Package metadata, reproducible Pixi environments (`default`/`prep`, `dev`, `physics`, opt-in `gnina-audit`), and locked dependencies. |
| [`references.bib`](references.bib), [`CITATION.cff`](CITATION.cff) | Verified primary BibTeX bibliography and machine-readable repository citation metadata. |
| [`LICENSE`](LICENSE), [`NOTICE`](NOTICE), [`LICENSE-DATA`](LICENSE-DATA), [`REUSE.toml`](REUSE.toml) | `Apache-2.0` code license and third-party attributions, `CC-BY-4.0` curated data/docs license, and per-path REUSE/SPDX annotations. |
| [`.github/workflows/ci.yml`](.github/workflows/ci.yml) | CI workflow running static checks, `pytest`, provenance verification, and manifest checks. |

## Key Terms and Naming Conventions

| Term | Meaning in This Repository |
|---|---|
| **`S1`** | Primary orthosteric specificity subpocket of closed ZIKV NS2B–NS3 protease (`cZiPro`), anchored by `B:Asp129` and `B:Tyr161`. |
| **`P4_3 2 2`** | Dominant space group of the closed WT ZIKV protease soaking system (`154` standardized holos) whose symmetry mate borders the pocket. |
| **`Track 1 / Track 2`** | Dual-track split: **Track 1** locks `122` high-coverage S1 targets to the `GFN2-xTB+ALPB` `cQM-IntCycle` trunk (`124/400` Policy `(c)` shipped with `2` reverts); **Track 2** routes `278` remaining targets through `Protenix-v1` + `OpenBind-0` (`276/400` shipped). |
| **`v6 / v8_sub1`** | Track-1 physics archive sub-releases shipped under Policy `(c)`: `19` baseline fixed-charge `v6` poses + `105` `cQM-IntCycle` refined `v8_sub1` poses (`103` locked + `2` reverts). |
| **`ob1_stage2_chunk0*`** | Historical Colab archive prefix preserved verbatim inside Stage 07 (`results/cofold_chunks/`) to keep immutable SHA-256 parity with `SHA256SUMS.txt` and release tarballs. |
| **`A5`** | Crystallographic two-fragment merging candidates (`81` hygiene-passing SDFs in `results/poses/a5_merges_blind400/`), acting solely as an indirect `CORE v2.2` tie-breaker (`0/400` direct wins; counterfactual removal shifts only `1/70` targets materially). |
| **`Batch-0`** | Post-`2025-06-30` temporal out-of-distribution validation set of `5` `P4_3 2 2` crystals (`9RM4`, `9RM6`, `9RM7`, `9QS2`, `9QSP`; `4/5` hits, `5/5` `LDDT-LP` wins). |
| **`CORE v2.2`** | Per-pose, dual-engine Gaussian KDE consensus similarity function (adapted from Broster et al., 2026) with logistic `B:Tyr161`-rotamer gating and engine/size-calibrated `chain_pair_iptm(B, C)`. |
| **`MSCS`** | Multiple Solvent Crystal Structures — here the `131`-DMSO crystallographic cosolvent hotspot map (`data/holo_library/zicpro_mscs_hotspots.json`). |
| **`OST`** | OpenStructure (`2.12.0`), the official reference evaluator whose `BiSyRMSD`, `lDDT-PLI`, and `LDDT-LP` scores `scoring.py` matches within `< 5 × 10⁻⁶`. |
| **`PB-27`** | The `27` non-RMSD physical validity checks from `PoseBusters v0.6.5` (`config="redock"`), passed `400/400` by `submission.zip`. |
| **`Stage-0 / GATE-001`** | Opt-in Stage-10 pre-submission falsification audit (`results/audit/stage0_verdict.json`; "Stage-0" denotes a pre-work Go/No-Go gate, not a stage before Stage 01). |
| **`S5 / S8 / S10`** | Submission iteration labels: `S5` is the frozen pure-physics milestone (`71.5%` Public-200); `S8` is the partial hybrid baseline compared in Stage-10 `GATE-001` (`74.0%`); `S10` is final certified Submission 10 (`72.50%` Blind-400, `73.0%` Public-200). |

## Known Limitations and Documented Errata

Several physical priors in this pipeline are specific to closed ZIKV NS2B–NS3 in `P4_3 2 2`.
Our symmetry wall, pH 4.8 soak shells, 131-DMSO `MSCS` hotspots, and `B:Tyr161 × B:Asp129` quadrant medoids all assume that crystal system; applying this workflow to another protein or space group requires rebuilding Stages 01–05.
In addition, both `Protenix-v1` and `OpenBind-0` share a 2025-06-30 PDB training cutoff covering 149/154 closed WT `P4_3 2 2` holos (96.75%) and 137/142 of `ZIKV-Bench-142` (96.48%, [`MODEL_PROVENANCE.json`](results/audit/MODEL_PROVENANCE.json)).
Track 2 therefore interpolates inside a heavily sampled fold rather than demonstrating zero-shot generalization.
Strict post-cutoff evidence rests on 5 `Batch-0` crystals (4/5 hits), 17 `unseen17` pocket-prior holdouts (16/17 accuracy), and Blind-400 (72.50%; implied Hidden-200 72.0%).

Frozen `submission.zip` also retains known physics simplifications.
Stage-08 `E2` soaking used vacuum `MMFF94s` (`dielModel=1`) with neutral `B:HIS51 = HID` across all 73 soaked targets, whereas Track-1 `v1` used salt-free `ALPB(water)` (`κ = 0`) and single-H link caps across 124 targets.
Furthermore, pH 4.8 vs. 7.4 remained unablated, and ZIKV catalytic `B:His51` retains constant-pH MD ambiguity (`HIP` vs. `HIE`).
Newer controls (`--soak-v2`, `--core-v22-hardened`, `--his51-state hip`, `v2_physics=True`) live in the codebase as opt-in flags rather than inside the frozen archive.

Post-freeze audits also document three specific archive errata.
First, because inter-residue protein-protein clashes were not gated, 31/400 shipped PDBs contain non-adjacent protein contacts below 2.00 Å.
Eight distal `Protenix-v1` C-terminal contacts fall below 1.50 Å at 20.9–26.3 Å from the ligand (tightest 1.134 Å on `blind_challenge_087`).
Five Policy `(b2)` `7ZLC` structures also carry a 1.531 Å standardization contact 10.1–13.2 Å from the ligand.
Second, ligand strain shows a small tail.
Five poses exceed 30 kcal/mol in vacuum `MMFF94s` (all-400 median 11.64; 95th percentile 23.21 kcal/mol).
Two are vacuum-electrostatic artifacts (`blind_challenge_275` and `276`, dropping to 6.0–6.7 kcal/mol at `ε = 78.4`), whereas three are genuine rollback-retained distortions (`blind_challenge_122`, `133`, and `135`).
Third, a tautomer-merging bug in frozen [`data/benchmark_142/benchmark_splits.json`](data/benchmark_142/benchmark_splits.json) left 8 equivalent pairs unmerged across folds, affecting zero Track-1 template benchmarks and 1/142 legacy baseline cases.

Across all 400 blinded targets, 110 still miss the `< 1.5 Å` and `> 0.80` success bar (54/200 Public-200 and 56/200 implied Hidden-200).
Stage-10 prospective risk triage flags those gaps ahead of crystal release on a looser 2.0 Å / 0.80 diagnostic scale, splitting Blind-400 into 217 Safe, 97 Borderline, and 86 High-Risk targets.
Inside Track 2, triage flags 89 engine splits, 34/276 targets with zero `<= 1.5 Å` cross-engine agreement, and 31 shared co-fold blindspots.
Note that covariate and pipeline shifts break strict exchangeability for 90% prediction intervals.
Five frozen LOSO ledger rows also carry documented scoring artifacts (`blind_challenge_186`, `211`, and `287` chiral mismatch; `108` and `371` seed-outlier mean).

## Compute, Disclosure, and Acknowledgments

Roughly five part-time days spanned our Day-1 baseline (`2026-12-10 15:51 UTC`) through final certified `S10` (`2026-12-16 01:07 UTC`).
That window reflects human research time spent on ideation, falsification, failure audits, and code hardening rather than compute duration.
Running the finished pipeline takes roughly one day of compute.
Recorded telemetry logs 22.2 GPU-hours across all six Stage-07 chunks on [Google Colab](https://colab.research.google.com/) NVIDIA L4 GPUs.
Chunks ran 3.1–4.4 h each at 3.45 GiB peak VRAM, finishing in ~4.4 h wall-clock when parallelized.
At typical Colab L4 rates (1.5–4.8 compute units/h at $9.99 per 100 units), those 22.2 h correspond to roughly $3 to $11 in cloud GPU compute.
All CPU stages ran on one Linux desktop (`Intel Core i9-12900K`, 16 cores / 24 threads, 32 GB RAM, `NVIDIA GeForce RTX 3060 Ti` 8 GiB).
Prep and verification finish in minutes: 89 s for Stage 02, 79 s for Stage 04, 5.8 min for `A5` merges, and ~40 s for Stage 09.
Stage-08 replay takes ~25 min on 12 cores (46.6 s final release; 3.7 s isolated `MDAnalysis`).
Track-1 `GFN2-xTB+ALPB` elapsed time is not logged in tracked telemetry.

AI coding assistants (**Gemini Neon** and **Gemini Carbon**) accelerated software implementation, test scaffolding, and documentation workflows throughout this repository.
Every scientific hypothesis, physical-chemistry analysis, negative-control design, modeling judgment, and final sign-off was directed and audited by the author.
Nobody should take these results on faith.
Despite 25 automated test modules, 7 structural release gates, and manual audits, mistakes can still slip into a codebase built at this pace.
Open an issue if you uncover an error, methodological flaw, or broken command, and we will fix it openly.

Finishing at 72.50% (290/400) still leaves 110 blinded targets, over a quarter of the benchmark, unsolved.
Substantial work remains in structure-based pose prediction.
Lasting progress depends on physical understanding, crystallographic care, and falsification rather than chasing small gains through iterative A/B tuning on a public leaderboard.

We thank [Dr. Jacob Durrant](https://durrantlab.pitt.edu/), [Dr. Andrea Berman](https://www.bermanlabpitt.org/), May Ahmed, Nacef Guessaymi, and Sanjana Parimi (University of Pittsburgh) for years of collaboration across computational and experimental structural biology.
We also thank the [OpenADMET](https://openadmet.org/) and [OpenBind](https://openbind.uk/) Consortium organizers for running an open, rigorous scientific benchmark.

## Licensing and Citation

Source code, Snakemake workflows, scripts, configuration, vendored challenge validator, and container definitions carry an **Apache-2.0** license ([`LICENSE`](LICENSE), [`NOTICE`](NOTICE)).
Curated tables, telemetry ledgers, and documentation carry a **CC-BY-4.0** license ([`LICENSE-DATA`](LICENSE-DATA)); upstream challenge inputs, MSAs, and RCSB structures retain their `Apache-2.0`, `CC-BY-4.0`, and `CC0-1.0` terms per [`REUSE.toml`](REUSE.toml), [`data/README.md`](data/README.md), and [`CITATION.cff`](CITATION.cff).

All predictions, structures, and analyses are research and benchmarking artifacts provided "as is" without warranty or fitness for clinical or therapeutic use, governed solely by [`LICENSE`](LICENSE) and [`LICENSE-DATA`](LICENSE-DATA).
