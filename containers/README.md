# Reproducible Execution Containers

The pipeline spans three incompatible software stacks: Python cheminformatics and workflow tooling, compiled physics engines (`OpenMM`, `AmberTools`, and `xtb`), and two GPU co-folding models whose PyTorch and `biotite` pins collide. We split these stacks across three containers declared in [`config/workflow.yaml`](../config/workflow.yaml) and attached to every execution rule under [`workflow/rules/`](../workflow/rules/). **Apptainer (`.sif`)** is the primary runtime for HPC and Linux; matching **Docker (`Dockerfile.*`)** recipes cover cloud and local Docker setups.

## Do You Need Containers? (Pixi vs. Apptainer)

You do not need containers for local verification or CPU replay. Snakemake enters containers only when passed `--use-singularity` (which invokes `apptainer` or `singularity`); otherwise, rules execute directly in your active shell environment.

Build only what your workflow mode needs:

- **Local verification (`check-all`, `verify-provenance`, `dag-check`):** No containers needed; run in `pixi run -e dev`.
- **CPU replay (`mode=replay`, default):** Runs locally in `pixi run -e dev` or inside `containers/core_cpu.sif`. No GPU weights or other images are needed.
- **Full GPU reproduction (`mode=full_gpu`):** Build all three images (`core_cpu.sif`, `physics_soak.sif`, and `cofold.sif`) and mount Stage-07 weights at `/weights`.

A single local Pixi environment cannot run `mode=full_gpu` end-to-end through Snakemake. In [`pixi.toml`](../pixi.toml), `dev` provides `snakemake` and [`provsnap`](https://github.com/scienting/provsnap) without `openmm` or `xtb`, whereas `physics` provides the physics stack without `snakemake`; Stage 07 also requires two isolated Python 3.12 virtual environments. Both CPU images (`core_cpu.def` and `physics_soak.def`) install from [`pixi.lock`](../pixi.lock) via `pixi install --locked`, so local Pixi runs and containerized CPU runs use identical pinned packages. By contrast, `cofold.def` resolves PyPI wheels live with `uv` at build time.

## Container Matrix

| Image | Apptainer Recipe | Docker Recipe | Hardware | Environment & Snakemake Scope |
|---|---|---|---|---|
| `core_cpu` | [`core_cpu.def`](core_cpu.def) | [`Dockerfile.core_cpu`](Dockerfile.core_cpu) | CPU | `pixi.lock` `default` + `dev` (`dev` first on `PATH`; `rdkit`, `gemmi`, `posebusters==0.6.5`, `MDAnalysis==2.11.0`, [`provsnap`](https://github.com/scienting/provsnap), `snakemake`, `pytest`, `ruff`, `mypy`). Runs Stages 01–04, Stage 05 (waters, MSCS hotspots), Stage 06 (verification), Stage 07 (`build_fragment_merges`, verification), Stages 08–09, and Stage-10 non-GNINA audits. |
| `physics_soak` | [`physics_soak.def`](physics_soak.def) | [`Dockerfile.physics_soak`](Dockerfile.physics_soak) | CPU | `pixi.lock` `physics` (`openmm`, `ambertools`, `xtb`, `rdkit`, `gemmi`, `posebusters==0.6.5`, `pdbfixer`, `vina`, `meeko`). Runs Stage 05 (`prepare_protomers`, `build_soak_shells` via `OpenMM`) and Stage 06 (`build_track1_physics_trunk` via `AmberTools` `tleap` and `xtb`) in `mode=full_gpu`. |
| `cofold` | [`cofold.def`](cofold.def) | [`Dockerfile.cofold`](Dockerfile.cofold) | NVIDIA GPU | `nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04` base with a Python 3.13 driver and isolated Python 3.12 `uv` venvs for `protenix==2.0.0` and `openfold3==0.5.1`. Runs Stage 07 (`run_cofold_chunk`) in `mode=full_gpu`. |

- **Stage-10 GNINA exception:** `extract_gnina_vina_loso_diagnostics` in [`workflow/rules/10_audits.smk`](../workflow/rules/10_audits.smk) declares `CORE_CPU_IMG`, but `core_cpu.def` omits `gnina v1.3.3` and the CUDA 12 / cuDNN 9 libraries from the opt-in `gnina-audit` environment so `core_cpu.sif` stays free of NVIDIA EULA libraries. Run GNINA extraction locally via `pixi run -e gnina-audit install-gnina` and `pixi run -e gnina-audit risk-triage-audit` (see [`stages/10_audits/README.md`](../stages/10_audits/README.md)), or bind-mount an external `gnina` binary and library directory via `opt_in_audits.gnina_bin` and `opt_in_audits.gnina_ld_library_path`. All other Stage-10 rules run directly in `core_cpu.sif`.
- **Determinism and rebuilds:** Both CPU recipes pin `PYTHONHASHSEED=0`, `OMP_NUM_THREADS=1`, and `OPENBLAS_NUM_THREADS=1` (`physics_soak.def` adds `OPENMM_CPU_THREADS=1`) for deterministic workers. `core_cpu.def` also exports `OB1_DEV_PYTHON` for isolated `MDAnalysis==2.11.0` validation in [`scripts/apply_hygiene_rules.py`](../scripts/apply_hygiene_rules.py). Because `pixi install --locked` installs `scienting-openbind1` editably against `/app/src` inside the image, rebuild the `.sif` file after editing `pixi.lock` or `src/`.

## Building and Running with Apptainer (Primary)

Build each `.sif` image from the repository root so `%files` resolves the lockfiles, package sources, and scripts. On HPC systems without root access, pass `--fakeroot` (or use your cluster's build service):

```bash
# Required for containerized mode=replay (and all CPU stages in mode=full_gpu):
apptainer build containers/core_cpu.sif containers/core_cpu.def

# Additional images required only for containerized mode=full_gpu:
apptainer build containers/physics_soak.sif containers/physics_soak.def
apptainer build containers/cofold.sif containers/cofold.def
```

Verify each built image with its embedded `%test` suite (Python imports, `posebusters==0.6.5`, `OpenMM`/`xtb`/`tleap`, and both Stage-07 CLIs):

```bash
apptainer test containers/core_cpu.sif
apptainer test containers/physics_soak.sif
apptainer test --nv containers/cofold.sif
```

Snakemake reads the `.sif` paths straight from [`config/workflow.yaml`](../config/workflow.yaml):

```bash
# Containerized CPU replay (uses core_cpu.sif):
pixi run -e dev snakemake --cores 12 --use-singularity --singularity-args "--bind $PWD"

# Containerized full GPU reproduction (uses core_cpu.sif, physics_soak.sif, and cofold.sif):
pixi run -e dev snakemake --cores 12 --resources gpu=1 \
  --use-singularity \
  --singularity-args "--nv --bind $PWD,/path/to/public_weights:/weights" \
  --config mode=full_gpu
```

## Inside `cofold`: Why Three Python Environments?

Installing `protenix==2.0.0` and `openfold3==0.5.1` in one environment fails. Their PyTorch, Lightning, NumPy, and `biotite` (`1.4.0` vs. `>=1.6`) pins collide.

[`cofold.def`](cofold.def) and [`Dockerfile.cofold`](Dockerfile.cofold) keep both engines separate under `/opt/envs/`, matching the three-environment split in [`stages/07_cofolding/cofold_colab.ipynb`](../stages/07_cofolding/cofold_colab.ipynb):

- **Driver (`/opt/envs/driver_py313/bin/python`, Python 3.13):** Default `python` on `PATH`. Runs [`scripts/run_batched_cofold.py`](../scripts/run_batched_cofold.py), links the frozen `195-aa` MSA cache, verifies CIF counts, and packs raw chunk tarballs.
- **Protenix (`/opt/envs/protenix_venv`, Python 3.12, symlinked at `/usr/local/bin/protenix`):** Invoked by [`scripts/cofold_utils.py`](../scripts/cofold_utils.py) with `LAYERNORM_TYPE=torch` and `--model_name protenix_base_20250630_v1.0.0 --use_template false --use_tfg_guidance false --sample 1 --use_seeds_in_json true` (precomputed `.a3m` paths sit in each chunk JSON). `LAYERNORM_TYPE=torch` disables Ninja CUDA JIT compilation to avoid toolkit-mismatch crashes.
- **OpenFold3 (`/opt/envs/of3_venv`, Python 3.12, symlinked at `/usr/local/bin/run_openfold`):** Runs `openfold3==0.5.1` (`run_openfold predict`) with `--use_templates false --use_msa_server false --num_model_seeds 5 --num_diffusion_samples 2` and a generated `openfold3_runner.yml`.

### GPU Precision, VRAM, and Host Drivers

In [`config/workflow.yaml`](../config/workflow.yaml), `threads.of3_precision` defaults to `bf16-mixed`, which requires Ampere or newer GPUs (`sm_80+`, e.g., L4, A100, or RTX 3090/4090). Peak VRAM on an NVIDIA L4 (`sm_89`) stayed near `3.5 GiB` (see [`stages/07_cofolding/README.md`](../stages/07_cofolding/README.md)). VRAM is rarely limiting.

Turing GPUs (`sm_75`, e.g., T4) lack native `bf16` support, so `bf16-mixed` fails or produces `NaN` values. Override precision on the CLI with `--config of3_precision=32-true` (handled directly by [`workflow/rules/07_cofolding.smk`](../workflow/rules/07_cofolding.smk)) or edit [`config/workflow.yaml`](../config/workflow.yaml).

Note that PyTorch wheels installed by `uv` bundle their own user-space CUDA and cuDNN libraries, which can target a newer CUDA release than the `12.4.1` base image. Your host NVIDIA driver passed through `--nv` must satisfy whatever CUDA version those wheels require.

## Public Weight Mounts (Stage 07 Only)

We do not bake third-party checkpoints into container images. For `mode=full_gpu`, place the unmodified public weights in a host directory (`~4–5 GB` total) and bind-mount that directory to `/weights` (matching `weights.*` in [`config/workflow.yaml`](../config/workflow.yaml)):

```text
/path/to/public_weights/          # bind-mounted to /weights
├── protenix_root/                # PROTENIX_ROOT_DIR (~2 GB; Protenix-v1 weights + CCD cache)
├── of3-ob-2025-06-30-174k.pt     # OpenBind-0 checkpoint (~2 GB)
└── openfold_cache/               # OPENFOLD_CACHE and OPENFOLD_CACHE_DIR (writable cache dir)
```

1. **Protenix-v1 (`Apache-2.0`):** Keep `--model_name protenix_base_20250630_v1.0.0` under `/weights/protenix_root`. Do not substitute `Protenix-v2` for commercial work; its weights are non-commercial. On offline HPC compute nodes, pre-populate `/weights/protenix_root` on a login node (or mount `/weights` writable) so `protenix` does not attempt a runtime download.
2. **OpenBind-0 (`Apache-2.0` code and weights; AWS Open Data `CC-BY-4.0`):** Place `of3-ob-2025-06-30-174k.pt` at `/weights/of3-ob-2025-06-30-174k.pt` alongside a writable `/weights/openfold_cache` directory.

## Recipe-Only Distribution Policy

This repository ships container **build recipes only** (`*.def` and `Dockerfile.*`, `Apache-2.0`). We never distribute pre-built images. Compiled images bundle third-party dependencies with separate redistribution terms:

- **CPU core image (`core_cpu`):** bundles `MDAnalysis` (`LGPL-2.1+`).
- **Physics soak image (`physics_soak`):** bundles `ambertools` (`GPL-3.0`/`LGPL-3.0`), `fftw` (`GPL-2.0+`), `xtb` (`LGPL-3.0`), Intel MKL, and transitive CUDA/ROCm libraries via `openmm`.
- **Co-folding GPU image (`cofold`):** bundles NVIDIA CUDA and cuDNN runtimes alongside PyTorch wheels.

Build these images for local use only; if you share compiled images, you must comply with upstream license terms.

## Optional: Building with Docker

If you prefer Docker over Apptainer, build from the repository root:

```bash
docker build -f containers/Dockerfile.core_cpu -t openbind-bc1-core-cpu:2026.12 .
docker build -f containers/Dockerfile.physics_soak -t openbind-bc1-physics-soak:2026.12 .
docker build -f containers/Dockerfile.cofold -t openbind-bc1-cofold:2026.12 .
```

Snakemake's `--use-singularity` runner consumes `.sif` files or OCI URIs rather than raw local Docker tags. Either convert local Docker images into `.sif` files (`apptainer build containers/core_cpu.sif docker-daemon://openbind-bc1-core-cpu:2026.12`), or push them to a registry and point `containers.*` in [`config/workflow.yaml`](../config/workflow.yaml) to `docker://<registry>/<image>:<tag>`.
