# OpenBind Blind Challenge 1 — Submission Certification

This document certifies [Scienting](https://scient.ing/)'s final [OpenBind Blind Challenge 1](https://huggingface.co/spaces/openadmet/openbind-blind-challenge-1) entry ([`results/releases/submission.zip`](releases/submission.zip)).
It stays in Git as an audit record only.
No uploaded archive includes it.

## Release Archives and Composition

The final archive builds on two immutable upstream releases: the frozen Track-1 physics trunk and the deterministic base assembly.
Full 64-character SHA-256 digests live in [`results/audit/MODEL_PROVENANCE.json`](audit/MODEL_PROVENANCE.json), [`results/audit/checkpoint_manifest.json`](audit/checkpoint_manifest.json), and [`config/workflow.yaml`](../config/workflow.yaml), while [`CHECKPOINTS.md`](../CHECKPOINTS.md) provides the human-readable summary index.

| Archive (`results/releases/`) | SHA-256 (12) | Bytes | Role |
|---|---|---:|---|
| [`track1_physics_trunk.zip`](releases/track1_physics_trunk.zip) | `a9272c59fc0b` | 12,283,020 | 400-target frozen Track-1 semiempirical QM end-point trunk (`GFN2-xTB+ALPB`, `cQM-IntCycle`), tracked in Git and mirrored on GitHub Releases, supplying the 122 locked S1 targets plus 2 Policy `(c)` reverts (`blind_challenge_192`, `blind_challenge_372`). |
| `base_assembly.zip` | `2eeebd3e9144` | 11,904,652 | Stage-08 base assembly combining Track 1 with 278 unlocked targets ranked from 5,560 co-fold mmCIFs. |
| [`submission.zip`](releases/submission.zip) | `730f804fb3f5` | 11,903,553 | Final certified archive, tracked in Git and mirrored on GitHub Releases (393 PDBs byte-identical to `base_assembly.zip`, plus 7 existing-pool refinements). |

Across the 400 submitted targets, three pose sources and four receptor policies define the final archive.
By pose source, 124 complexes come from the Track-1 semiempirical QM trunk (`T1`: 105 `v8_sub1` cQM plus 19 `v6`, `B:HIS51 = HIP +1`), 177 come from `Protenix-v1`, and 99 come from `OpenBind-0` (`OpenFold3`).
By receptor policy, 177 retain raw co-folds under Policy `(a)`, 56 undergo tethered soaking under Policy `(b1)`, and 43 fall back to clean quadrant medoids under Policy `(b2)` (26 raw, 17 soaked).
The remaining 124 complexes retain Track-1 coordinates verbatim under Policy `(c)`.
Stage-08's `E2` RDKit all-`MMFF94s` frozen-shell solver (`scripts/select_and_assemble.py`, `B:HIS51 = HID` in frozen replay) minimized all 73 soaked targets (56 Policy `(b1)` plus 17 Policy `(b2)`).
Zero banned crystal receptors entered the archive.

## Final Blind-400 and Live Public-200 Evaluation Results

Final Blind-400 standings from the [December 18, 2026 OpenBind announcement](https://openbind.uk/news/wrapping-up-the-first-openbind-blind-challenge-the-final-zika-ns2b-ns3-leaderboard/) and live Public-200 evaluation metrics recorded at submission time live in [`results/audit/submission_leaderboard.json`](audit/submission_leaderboard.json).
Binary success requires `BiSyRMSD < 1.5 Å`, `lDDT-PLI > 0.80`, 27/27 PoseBusters v0.6.5 pass, and exact ligand stereochemistry.
`LDDT-LP` serves strictly as an auxiliary pocket diagnostic and does not enter the binary success criterion.
Full all-400 continuous averages (`BiSyRMSD = 1.6013 ± 0.1079 Å`, `lDDT-PLI = 0.8551 ± 0.0105`, `LDDT-LP = 0.9800 ± 0.0011`) are archived in [`results/audit/submission_leaderboard.json`](audit/submission_leaderboard.json), while raw unblinded crystal structures stay gitignored locally with coordinate-free post-mortem analytics in [`results/audit/postmortem_summary.json`](audit/postmortem_summary.json).

| Metric | Value |
|---|---|
| Submitted (UTC) | `2026-12-16 01:07` |
| Final Blind-400 Success Rate (Dec 18, 2026) | **72.50% (290/400)** (1σ SE = 2.23 pp; 95% Wilson [67.93%, 76.65%]) |
| Final Blind-400 Standing | **Rank 18/51 eligible teams** (18/56 with 5 baselines; Tier 4) |
| Implied Hidden-200 Success Rate | **72.0% (144/200)** (-1.0 pp vs. live Public-200) |
| Live Public-200 Leaderboard Rank | 17/97 (at challenge close) |
| Live Public-200 Success Rate | 73.0% (146/200; 1σ SE = 3.14 pp; 95% Wilson [66.46%, 78.68%]) |
| PoseBusters (`redock`) & Stereo | 200/200 live (400/400 offline; 0/400 CIP or *E*/*Z* inversions) |
| Mean `BiSyRMSD` (Public-200) | 1.5286 ± 0.1482 Å (147/200 < 1.5 Å) |
| Mean `lDDT-PLI` (Public-200) | 0.8586 ± 0.0151 (157/200 > 0.80) |
| Mean `LDDT-LP` (Public-200) | 0.9803 ± 0.0015 (auxiliary diagnostic) |

## Offline Structural Certification

We audited all 400 PDB files in `results/releases/submission.zip` against seven independent checks.
Every structure passed; [`results/releases/submission.telemetry.json`](releases/submission.telemetry.json) holds the complete per-target ledger.

| Check | Criterion | Result |
|---|---|---|
| PoseBusters `redock` & dual topology | All 27 non-RMSD validity checks (`posebusters==0.6.5`; necessary physical floor) + CONECT & CONECT-stripped `proximityBonding=True` | `400 / 400` |
| Official challenge validator | Isolated `MDAnalysis==2.11.0` ([`resources/openbind_tutorial/structure_validation.py`](../resources/openbind_tutorial/structure_validation.py)) | `400 / 400` (`0` errors) |
| 3D stereochemistry | Cleared-tag RDKit IUPAC-2013 CIP chirality, *E*/*Z*, and tetrahedral volume | `400 / 400` (`0` inversions) |
| Protein bond, peptide, `omega`, & chirality | Non-sulfur covalent bonds in `[1.15, 1.65] Å` (within `0.15 Å` of Engh–Huber ideals); Proline-aware peptide bonds within `0.15 Å` (`1.341` Pro / `1.329` non-Pro; ceilings `1.491 / 1.479 Å`, max realized `1.4741 Å`), `omega` planarity, and L-AA `CA` + `ILE`/`THR` `CB` chirality | `400 / 400` (`0` violations) |
| `P4_3 2 2` symmetry-mate wall | Minimum clearance `>= 2.35 Å` via live `gemmi` periodic `P4_3 2 2` symmetry check (`pdb_000029hn.cif.gz` frame) | `400 / 400` (`0` clashes) |
| Receptor hygiene | Zero banned crystal receptors (`7H22`, `7I9Q`, `7I9O` geometric/dual-site outliers; `7IAD` low-res `2.35 Å` / high-`B` `59.1 Å²` redundancy exclusion) | `400 / 400` (`0` banned) |
| Archive and PDB formatting | Flat `blind_challenge_001.pdb`–`400.pdb`, exact `n_ter == 2`, `flavor=4` `CONECT`, deterministic timestamps, zero metadata headers | `400 / 400` |

## Stage-08 Refinement Audit

We kept `base_assembly.zip` immutable and applied two deterministic post-assembly passes that changed 7 of the 400 targets.
Every replacement came from an existing Stage-07 co-folding pool or the frozen Track-1 trunk.
Neither pass generated new poses.

First, Hygiene Rule `(b)` ([`scripts/apply_hygiene_rules.py`](../scripts/apply_hygiene_rules.py)) flagged two base-assembly co-folded receptors carrying a single distal peptide bond above 1.479 Å (`blind_challenge_294` at 1.6472 Å and `blind_challenge_339` at 1.5905 Å).
Both cleared PoseBusters and the 1.65 Å cutoff, yet clean in-cluster siblings sat well inside the `<= 1.50 Å` search window (0.095 Å and 0.148 Å ligand RMSD).
Swapping both left 0/400 co-fold peptide bonds above 1.479 Å.

Second, Hygiene Rule `(a)` ([`scripts/apply_hygiene_rules.py`](../scripts/apply_hygiene_rules.py)) caught `blind_challenge_372`, the only target that fell back past rank 0 onto an isolated rank-19 outlier despite strong top-rank consensus.
Rule `(a)` reverted it cleanly to the verbatim Track-1 pose.
Third, existing-pool medoid arbitration ([`scripts/build_final_release.py`](../scripts/build_final_release.py)) replaced soaked or misaligned picks on four targets (`blind_challenge_067`, `blind_challenge_137`, `blind_challenge_354`, and `blind_challenge_356`) with crystal-consistent raw Policy `(a)` poses already present in their Stage-07 pools.

[`results/releases/submission.telemetry.json`](releases/submission.telemetry.json) logs per-target pose tags, receptor policies, chiral-reconstruction flags, and all 7 surgical patch records (including the 4 medoid rationales and patched-target strain).
For `CORE v2.2` weights, `A5` tie-breakers, and receptor cascade thresholds, see [`stages/08_assembly/README.md`](../stages/08_assembly/README.md); [`CHECKPOINTS.md`](../CHECKPOINTS.md) indexes all artifacts across Stages 01–10.
