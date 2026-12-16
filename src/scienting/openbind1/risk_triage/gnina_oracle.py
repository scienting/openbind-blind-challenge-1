# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Strictly post-hoc diagnostic pure-CPU GNINA + Vina conformational oracle.

GNINA and Vina poses produced here are NEVER candidate poses for submission assembly;
they serve exclusively as an independent Stage-10 post-hoc diagnostic cross-check on
final submitted structures in ``results/releases/submission.zip``.
"""

from __future__ import annotations

import dataclasses
import math
import os
import pathlib
import shutil
import subprocess
import tempfile
import time
from typing import Any

import gemmi
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

from scienting.openbind1 import scoring
from scienting.openbind1.risk_triage.types import (
    BISY_FAIL_THRESHOLD_AA,
    PLI_FAIL_THRESHOLD,
    VINA_BOLTZMANN_KT_KCAL_MOL,
    GninaBinaryNotFoundError,
    GninaOracleConfig,
    GninaOracleError,
    GninaOracleSummary,
)


def resolve_gnina_binary(explicit_path: str | pathlib.Path | None = None) -> pathlib.Path:
    """Resolve the post-hoc diagnostic GNINA binary or fail fast with GninaBinaryNotFoundError."""
    candidates: list[str] = []
    if explicit_path is not None and str(explicit_path).strip():
        candidates.append(str(explicit_path))
    env_bin = os.environ.get("GNINA_BIN", "").strip()
    if env_bin:
        candidates.append(env_bin)
    which_bin = shutil.which("gnina")
    if which_bin:
        candidates.append(which_bin)

    for cand in candidates:
        path = pathlib.Path(cand)
        if path.is_file() and os.access(path, os.X_OK):
            return path.resolve()
    msg = (
        "Post-hoc diagnostic GNINA binary not found. Pass --gnina-bin /path/to/gnina, "
        "set GNINA_BIN, or place 'gnina' on PATH."
    )
    raise GninaBinaryNotFoundError(msg)


def _gnina_env(ld_library_path: str | None, gnina_bin: str = "") -> dict[str, str]:
    env = os.environ.copy()
    lib_dirs: list[str] = [ld_library_path] if ld_library_path else []
    if not lib_dirs:
        for base in (
            pathlib.Path(gnina_bin).resolve().parents[1] if gnina_bin else None,
            env.get("CONDA_PREFIX"),
        ):
            if base and (cand := pathlib.Path(base) / "lib").is_dir():
                lib_dirs.append(str(cand))
    if lib_dirs:
        prev = env.get("LD_LIBRARY_PATH", "")
        prefix = ":".join(dict.fromkeys(lib_dirs))
        env["LD_LIBRARY_PATH"] = f"{prefix}:{prev}" if prev else prefix
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        env[var] = "1"
    return env


def _prop_float(mol: Chem.Mol, key: str, default: float = float("nan")) -> float:
    if not mol.HasProp(key):
        return default
    try:
        val = float(mol.GetProp(key))
    except ValueError:
        return default
    return val if math.isfinite(val) else default


def _build_fresh_conformer(smiles: str, *, seed: int) -> Chem.Mol:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        msg = f"Invalid SMILES for fresh GNINA conformer generation: {smiles!r}"
        raise GninaOracleError(msg)
    mol_h = Chem.AddHs(mol)
    allchem: Any = AllChem
    ps = allchem.ETKDGv3()
    ps.randomSeed = seed
    if (
        allchem.EmbedMolecule(mol_h, ps) != 0
        and allchem.EmbedMolecule(mol_h, randomSeed=seed, useRandomCoords=True) != 0
    ):
        allchem.Compute2DCoords(mol_h)
    if allchem.MMFFHasAllMoleculeParams(mol_h):
        allchem.MMFFOptimizeMolecule(mol_h, mmffVariant="MMFF94s", maxIters=200)
    else:
        allchem.UFFOptimizeMolecule(mol_h, maxIters=200)
    return mol_h


def _read_gnina_sdf(
    path: pathlib.Path,
    template_smiles: str,
) -> list[tuple[Chem.Mol, dict[str, float]]]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    tmpl_raw = Chem.MolFromSmiles(template_smiles)
    if tmpl_raw is None:
        msg = f"Invalid template SMILES for GNINA SDF parsing: {template_smiles!r}"
        raise GninaOracleError(msg)
    tmpl = Chem.RemoveAllHs(tmpl_raw)
    out: list[tuple[Chem.Mol, dict[str, float]]] = []
    for raw in Chem.SDMolSupplier(str(path), removeHs=True, sanitize=False):
        if raw is None:
            continue
        props = {
            "vina": _prop_float(raw, "minimizedAffinity"),
            "min_rmsd": _prop_float(raw, "minimizedRMSD", 0.0),
            "cnn_score": _prop_float(raw, "CNNscore"),
            "cnn_aff": _prop_float(raw, "CNNaffinity"),
            "cnn_vs": _prop_float(raw, "CNN_VS"),
            "cnn_var": _prop_float(raw, "CNNaffinity_variance"),
        }
        try:
            mol = Chem.Mol(raw)
            Chem.SanitizeMol(mol)
            mol = Chem.RemoveAllHs(mol)
            Chem.AssignStereochemistryFrom3D(mol, replaceExistingTags=True)
        except ValueError:
            try:
                assign_bo: Any = AllChem.AssignBondOrdersFromTemplate
                mol = assign_bo(tmpl, Chem.RemoveAllHs(raw, sanitize=False))
                Chem.SanitizeMol(mol)
                Chem.AssignStereochemistryFrom3D(mol, replaceExistingTags=True)
            except ValueError:
                continue
        out.append((mol, props))
    return out


def _failed_summary(err: str, wall_s: float) -> GninaOracleSummary:
    nan = float("nan")
    nan_fields: dict[str, Any] = {
        f.name: nan
        for f in dataclasses.fields(GninaOracleSummary)
        if f.name
        not in {"gnina_ok", "gnina_err", "n_docked_modes", "gnina_wall_s", "top1_cnn_mol_block"}
    }
    return GninaOracleSummary(
        gnina_ok=False, gnina_err=err, n_docked_modes=0, gnina_wall_s=wall_s, **nan_fields
    )


def _run_gnina_cmd(
    config: GninaOracleConfig,
    rec_p: pathlib.Path,
    lig_p: pathlib.Path,
    out_p: pathlib.Path,
    extra_args: list[str],
    *,
    env: dict[str, str],
    timeout_s: int,
) -> subprocess.CompletedProcess[str]:
    cnn_flags = ["--cnn", config.cnn_preset] if config.cnn_preset else []
    cmd = [
        config.gnina_bin,
        "-r",
        str(rec_p),
        "-l",
        str(lig_p),
        "--cnn_scoring",
        "rescore",
        *cnn_flags,
        "--no_gpu",
        "--cpu",
        "1",
        *extra_args,
        "-o",
        str(out_p),
    ]
    return subprocess.run(
        cmd, env=env, capture_output=True, text=True, timeout=timeout_s, check=False
    )


def run_gnina_oracle_single(
    rec_st: gemmi.Structure,
    sub_mol: Chem.Mol,
    smiles: str,
    *,
    config: GninaOracleConfig,
    seed: int = 42,
    strict: bool = False,
) -> GninaOracleSummary:
    """Run pure-CPU post-hoc diagnostic GNINA + Vina evaluation on one submitted complex."""
    t0 = time.perf_counter()
    env = _gnina_env(config.ld_library_path, config.gnina_bin)
    rec_dimer = scoring.extract_active_heterodimer(rec_st)
    rec_dimer.remove_alternative_conformations()
    rec_dimer.remove_hydrogens()

    sub_heavy = Chem.RemoveAllHs(Chem.Mol(sub_mol))
    Chem.AssignStereochemistryFrom3D(sub_heavy, replaceExistingTags=True)
    sub_h = Chem.AddHs(sub_heavy, addCoords=True)
    fresh_h = _build_fresh_conformer(smiles, seed=seed)
    n_heavy = max(1, sub_heavy.GetNumAtoms())

    def _fail(reason: str) -> GninaOracleSummary:
        if strict:
            raise GninaOracleError(reason)
        return _failed_summary(reason, time.perf_counter() - t0)

    with tempfile.TemporaryDirectory(prefix="gnina_diag_") as td:
        tdp = pathlib.Path(td)
        rec_p, sub_p, fresh_p = tdp / "rec.pdb", tdp / "sub.sdf", tdp / "fresh.sdf"
        so_p, min_p, dk_p = tdp / "score_only.sdf", tdp / "minimize.sdf", tdp / "dock.sdf"
        rec_p.write_text(rec_dimer.make_pdb_string(), encoding="utf-8")
        for path, mol_obj in ((sub_p, sub_h), (fresh_p, fresh_h)):
            writer = Chem.SDWriter(str(path))
            writer.write(mol_obj)
            writer.close()

        try:
            p_so = _run_gnina_cmd(
                config,
                rec_p,
                sub_p,
                so_p,
                ["--score_only"],
                env=env,
                timeout_s=config.timeout_score_s,
            )
        except subprocess.TimeoutExpired:
            return _fail(f"score_only_timeout_{config.timeout_score_s}s")
        so_mols = _read_gnina_sdf(so_p, smiles)
        if not so_mols:
            return _fail(f"score_only_rc={p_so.returncode}:{p_so.stderr[:160]}")
        so_pr = so_mols[0][1]

        try:
            _run_gnina_cmd(
                config,
                rec_p,
                sub_p,
                min_p,
                ["--minimize"],
                env=env,
                timeout_s=config.timeout_score_s,
            )
        except subprocess.TimeoutExpired:
            return _fail(f"minimize_timeout_{config.timeout_score_s}s")
        min_mols = _read_gnina_sdf(min_p, smiles)
        if not min_mols:
            return _fail("minimize_empty_output")
        min_pr = min_mols[0][1]

        dock_args = [
            "--autobox_ligand",
            str(sub_p),
            "--autobox_add",
            str(config.autobox_add_aa),
            "--exhaustiveness",
            str(config.exhaustiveness),
            "--num_modes",
            str(config.num_modes),
            "--seed",
            str(seed),
        ]
        try:
            p_dk = _run_gnina_cmd(
                config, rec_p, fresh_p, dk_p, dock_args, env=env, timeout_s=config.timeout_dock_s
            )
        except subprocess.TimeoutExpired:
            return _fail(f"dock_timeout_{config.timeout_dock_s}s")
        dk_mols = _read_gnina_sdf(dk_p, smiles)
        if not dk_mols:
            return _fail(f"dock_rc={p_dk.returncode}:{p_dk.stderr[:160]}")

    mode_bisys: list[float] = []
    mode_plis: list[float] = []
    mode_fails: list[float] = []
    mode_cnns: list[float] = []
    mode_affs: list[float] = []
    mode_vinas: list[float] = []
    valid_mols: list[Chem.Mol] = []
    for dk_mol, pr in dk_mols:
        if not (math.isfinite(pr["vina"]) and math.isfinite(pr["cnn_score"])):
            continue
        bisy, pli = scoring.compute_bisy_rmsd_and_lddt_pli(
            rec_dimer, dk_mol, rec_dimer, sub_heavy, bs_radius=4.0, add_mdl_contacts=True
        )
        if not (math.isfinite(bisy) and math.isfinite(pli)):
            continue
        mode_bisys.append(float(bisy))
        mode_plis.append(float(np.clip(pli, 0.0, 1.0)))
        mode_fails.append(
            1.0 if (bisy >= BISY_FAIL_THRESHOLD_AA or pli <= PLI_FAIL_THRESHOLD) else 0.0
        )
        mode_cnns.append(float(np.clip(pr["cnn_score"], 0.0, 1.0)))
        mode_affs.append(float(pr["cnn_aff"]) if math.isfinite(pr["cnn_aff"]) else 0.0)
        mode_vinas.append(float(pr["vina"]))
        valid_mols.append(dk_mol)

    if not mode_bisys:
        return _fail("no_ost_scorable_modes")

    arr_bisy = np.asarray(mode_bisys, dtype=np.float64)
    arr_pli = np.asarray(mode_plis, dtype=np.float64)
    arr_fail = np.asarray(mode_fails, dtype=np.float64)
    arr_cnn = np.asarray(mode_cnns, dtype=np.float64)
    arr_aff = np.asarray(mode_affs, dtype=np.float64)
    arr_vina = np.asarray(mode_vinas, dtype=np.float64)
    idx_cnn = int(np.argmax(arr_cnn))
    idx_vina = int(np.argmin(arr_vina))

    w_cnn = arr_cnn**2 + 1e-4
    w_cnn /= float(np.sum(w_cnn))
    ens_bisy_c = float(np.sum(w_cnn * arr_bisy))
    ens_bisy_std_c = float(np.sqrt(max(0.0, float(np.sum(w_cnn * (arr_bisy - ens_bisy_c) ** 2)))))
    w_vina = np.exp(
        np.clip(-(arr_vina - float(np.min(arr_vina))) / VINA_BOLTZMANN_KT_KCAL_MOL, -30.0, 0.0)
    )
    w_vina /= float(np.sum(w_vina))

    return GninaOracleSummary(
        gnina_ok=True,
        gnina_err="",
        n_docked_modes=len(arr_bisy),
        sub_vina_raw=so_pr["vina"],
        sub_cnn_raw=so_pr["cnn_score"],
        sub_cnnaff_raw=so_pr["cnn_aff"],
        sub_cnnvs_raw=so_pr["cnn_vs"],
        sub_cnnvar_raw=so_pr["cnn_var"],
        sub_vina_min=min_pr["vina"],
        sub_min_rmsd=min_pr["min_rmsd"],
        sub_cnn_min=min_pr["cnn_score"],
        sub_cnnaff_min=min_pr["cnn_aff"],
        sub_vina_le=min_pr["vina"] / float(n_heavy),
        top1_cnn_score=float(arr_cnn[idx_cnn]),
        top1_cnn_aff=float(arr_aff[idx_cnn]),
        top1_cnn_vina=float(arr_vina[idx_cnn]),
        top1_cnn_bisy=float(arr_bisy[idx_cnn]),
        top1_cnn_pli=float(arr_pli[idx_cnn]),
        top1_vina_score=float(arr_vina[idx_vina]),
        top1_vina_cnn=float(arr_cnn[idx_vina]),
        top1_vina_bisy=float(arr_bisy[idx_vina]),
        top1_vina_pli=float(arr_pli[idx_vina]),
        gnina_ens_bisy=ens_bisy_c,
        gnina_ens_pli=float(np.sum(w_cnn * arr_pli)),
        gnina_ens_fail=float(np.sum(w_cnn * arr_fail)),
        gnina_ens_bisy_std=ens_bisy_std_c,
        vina_ens_bisy=float(np.sum(w_vina * arr_bisy)),
        vina_ens_pli=float(np.sum(w_vina * arr_pli)),
        vina_ens_fail=float(np.sum(w_vina * arr_fail)),
        delta_vina_gap=max(0.0, float(min_pr["vina"]) - float(arr_vina[idx_vina])),
        delta_cnn_gap=max(0.0, float(arr_cnn[idx_cnn]) - float(so_pr["cnn_score"])),
        delta_cnnaff_gap=max(0.0, float(np.max(arr_aff)) - float(so_pr["cnn_aff"])),
        min_mode_bisy=float(np.min(arr_bisy)),
        frac_modes_agree_2a=float(np.mean(arr_bisy < BISY_FAIL_THRESHOLD_AA)),
        gnina_wall_s=time.perf_counter() - t0,
        top1_cnn_mol_block=str(Chem.MolToMolBlock(valid_mols[idx_cnn])),
    )
