# OpenBind Blind Challenge 1 — Submission Certification

This document certifies [Scienting](https://scient.ing/)'s final [OpenBind Blind Challenge 1](https://huggingface.co/spaces/openadmet/openbind-blind-challenge-1) entry ([`results/releases/submission.zip`](releases/submission.zip)).
It stays in Git as an audit record only.
No uploaded archive includes it.

## Release Archives and Composition

The final archive builds on two immutable upstream releases: the frozen Track-1 physics trunk and the deterministic base assembly.
Full 64-character SHA-256 digests live in [`results/audit/MODEL_PROVENANCE.json`](audit/MODEL_PROVENANCE.json), [`results/audit/checkpoint_manifest.json`](audit/checkpoint_manifest.json), and [`config/workflow.yaml`](../config/workflow.yaml), while [`CHECKPOINTS.md`](../CHECKPOINTS.md) provides the human-readable summary index.

| Archive (`results/releases/`) | SHA-256 (12) | Bytes | Role |
|---|---|---:|---|
| `track1_physics_trunk.zip` | `a9272c59fc0b` | 12,283,020 | 400-target frozen Track-1 semiempirical QM end-point trunk (`GFN2-xTB+ALPB`, `cQM-IntCycle`) supplying the 122 locked S1 targets plus 2 Policy `(c)` reverts (`blind_challenge_192`, `blind_challenge_372`). |
| `base_assembly.zip` | `2eeebd3e9144` | 11,904,652 | Stage-08 base assembly combining Track 1 with 278 unlocked targets ranked from 5,560 co-fold mmCIFs. |
| [`submission.zip`](releases/submission.zip) | `730f804fb3f5` | 11,903,553 | Final certified archive, tracked in Git and mirrored on GitHub Releases (393 PDBs byte-identical to `base_assembly.zip`, plus 7 existing-pool refinements). |

Across the 400 submitted targets, three pose sources and four receptor policies define the final archive:

- **Pose sources:** `124` from the Track-1 semiempirical QM trunk (`T1`: `105` `v8_sub1` cQM + `19` `v6`, `B:HIS51 = HIP (+1)`), `177` from Protenix-v1, and `99` from OpenBind-0 (OpenFold3).
- **Receptor cascade:** `177` keep raw co-fold receptors, `56` use tethered soaking, and `43` fall back to clean crystal medoids (`26` raw, `17` soaked). The remaining `124` retain Track-1 complexes verbatim.

Stage-08's `E2` RDKit all-`MMFF94s` frozen-shell solver (`scripts/select_and_assemble.py`, `B:HIS51 = HID (0)` in frozen replay) minimized all `73/73` soaked targets (`56` Policy `(b1)` + `17` Policy `(b2)` soak).
Zero banned crystal receptors entered the archive.

## Public-200 Evaluation Results

We recorded the official public-200 evaluation metrics at submission time ([`results/audit/submission_leaderboard.json`](audit/submission_leaderboard.json)).
`LDDT-LP` serves as an auxiliary pocket diagnostic and does not enter the binary success criterion (`BiSyRMSD < 1.5 Å`, `lDDT-PLI > 0.80`, and PoseBusters pass).

| Metric | Value |
|---|---|
| Submitted (UTC) | `2026-12-16 01:07` |
| Public-200 Leaderboard Rank | **17 / 97** (`#1` among `20` `Open Code = Yes` entries) |
| Success rate | `73.0%` (`146 / 200`) |
| PoseBusters (`redock`) | `200 / 200` |
| Mean `BiSyRMSD` | `1.5286 ± 0.1482 Å` (`147 / 200 < 1.5 Å`) |
| Mean `lDDT-PLI` | `0.8586 ± 0.0151` (`157 / 200 > 0.80`) |
| Mean `LDDT-LP` | `0.9803 ± 0.0015` (auxiliary diagnostic) |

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

- **Hygiene Rule `(b)` ([`scripts/apply_hygiene_rules.py`](../scripts/apply_hygiene_rules.py)):** Two base-assembly co-folded receptors (`blind_challenge_294` at `1.6472 Å` and `blind_challenge_339` at `1.5905 Å`) carried a single distal peptide bond above `1.479 Å` (`1.329 + 0.15 Å`). Both cleared PoseBusters and the `1.65 Å` cutoff, yet clean in-cluster siblings sat well inside the `<= 1.50 Å` search window (`0.095 Å` and `0.148 Å` ligand RMSD). Swapping both left `0/400` co-fold peptide bonds above `1.479 Å`.
- **Hygiene Rule `(a)` ([`scripts/apply_hygiene_rules.py`](../scripts/apply_hygiene_rules.py)):** Only `blind_challenge_372` fell back past rank 0 onto an isolated rank-19 outlier despite strong top-rank consensus. Rule `(a)` reverted it to the verbatim Track-1 pose.
- **Medoid arbitration ([`scripts/build_final_release.py`](../scripts/build_final_release.py)):** Four targets (`blind_challenge_067`, `blind_challenge_137`, `blind_challenge_354`, and `blind_challenge_356`) replaced soaked or misaligned picks with crystal-consistent raw Policy `(a)` poses from their Stage-07 pools.

[`results/releases/submission.telemetry.json`](releases/submission.telemetry.json) logs per-target pose tags, receptor policies, chiral-reconstruction flags, and all 7 surgical patch records (including the 4 medoid rationales and patched-target strain).
For `CORE v2.2` weights, `A5` tie-breakers, and receptor cascade thresholds, see [`stages/08_assembly/README.md`](../stages/08_assembly/README.md); [`CHECKPOINTS.md`](../CHECKPOINTS.md) indexes all artifacts across Stages `01`–`10`.
