# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""xTB binary discovery, XYZ I/O, single-point execution, and pH 4.8 ligand 3D prep."""

from __future__ import annotations

import math
import os
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from rdkit import Chem
from rdkit.Chem import rdForceFieldHelpers
from rdkit.Geometry import Point3D

from scienting.openbind1.physics.types import (
    DEFAULT_BOUNDARY_CAP_CUTOFF_ANG,
    XTBExecutionError,
)
from scienting.openbind1.prep.protonation import protonate_ligand_ph48

_PTABLE = Chem.GetPeriodicTable()


def sym_for_z(z: int) -> str:
    """Return chemical element symbol for atomic number ``z``."""
    return str(_PTABLE.GetElementSymbol(int(z)))


def xtb_worker_env() -> dict[str, str]:
    """Build deterministic single-threaded environment dict for ``xtb`` workers."""
    return {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
    }


def resolve_xtb_bin(explicit_bin: Path | None = None) -> Path:
    """Locate executable ``xtb`` binary in explicit path, pixi physics env, or PATH."""
    candidates: list[Path] = []
    if explicit_bin is not None:
        candidates.append(explicit_bin)
    env_bin = os.environ.get("OPENBIND_XTB_BIN")
    if env_bin:
        candidates.append(Path(env_bin))
    candidates.append(Path(".pixi/envs/physics/bin/xtb"))
    exe_parents = Path(sys.executable).resolve().parents
    if len(exe_parents) >= 3:
        candidates.append(exe_parents[2] / "physics" / "bin" / "xtb")
    found = shutil.which("xtb")
    if found:
        candidates.append(Path(found))
    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand.resolve()
    msg = "GFN2-xTB binary `xtb` not found; activate pixi `physics` environment or pass --xtb-bin."
    raise XTBExecutionError(msg)


def write_xyz(path: Path, elements: Sequence[str], coords_ang: NDArray[np.float64]) -> None:
    """Write float64 Cartesian ``.xyz`` coordinates."""
    lines = [str(len(elements)), path.stem]
    for el, (x, y, z) in zip(elements, coords_ang, strict=True):
        lines.append(f"{el:<3s} {float(x):18.10f} {float(y):18.10f} {float(z):18.10f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def read_xyz(path: Path) -> tuple[list[str], NDArray[np.float64]]:
    """Read Cartesian ``.xyz`` file into ``(elements, coords_ang)``."""
    raw = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    n_atoms = int(raw[0].split()[0])
    body = raw[2 : 2 + n_atoms] if len(raw) >= 2 + n_atoms else raw[1 : 1 + n_atoms]
    els: list[str] = []
    pts: list[list[float]] = []
    for ln in body:
        toks = ln.split()
        els.append(toks[0])
        pts.append([float(toks[1]), float(toks[2]), float(toks[3])])
    return els, np.asarray(pts, dtype=np.float64)


def run_xtb_sp_detailed(
    xtb_bin: Path,
    xyz_name: str,
    charge: int,
    work_dir: Path,
    *,
    input_file: str | None = None,
    alpb_solvent: str | None = "water",
    timeout_s: int = 180,
) -> tuple[bool, float | None, float | None, NDArray[np.float64] | None, float]:
    """Run ``xtb --gfn 2 --sp`` and parse ``(ok, total_eh, gsolv_eh, mulliken_q, elapsed_s)``."""
    cmd = [
        str(xtb_bin),
        xyz_name,
        "--gfn",
        "2",
        "--chrg",
        str(int(charge)),
        "--sp",
        "--parallel",
        "1",
    ]
    if alpb_solvent:
        cmd.extend(["--alpb", alpb_solvent])
    if input_file:
        cmd.extend(["--input", input_file])

    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            cwd=work_dir,
            capture_output=True,
            text=True,
            check=False,
            env=xtb_worker_env(),
            timeout=int(timeout_s),
        )
    except subprocess.TimeoutExpired:
        return False, None, None, None, float(timeout_s)

    dt = round(time.perf_counter() - t0, 3)
    e_matches = re.findall(r"TOTAL ENERGY\s+([-+]?\d+\.\d+)", proc.stdout)
    e_eh = float(e_matches[-1]) if e_matches else None
    m_gs = re.search(r"->\s*Gsolv\s+([-+]?\d+\.\d+)", proc.stdout)
    gsolv_eh = float(m_gs.group(1)) if m_gs else None

    charges_arr: NDArray[np.float64] | None = None
    chg_p = work_dir / "charges"
    if chg_p.is_file():
        toks = chg_p.read_text(encoding="utf-8").split()
        if toks:
            charges_arr = np.array([float(t) for t in toks], dtype=np.float64)

    ok = bool(proc.returncode == 0 and e_eh is not None and math.isfinite(e_eh))
    return ok, e_eh, gsolv_eh, charges_arr, dt


def run_xtb_opt_alpb(
    xtb_bin: Path,
    xyz_name: str,
    charge: int,
    work_dir: Path,
    *,
    opt_level: str = "crude",
    input_file: str | None = None,
    timeout_s: float = 240.0,
) -> bool:
    """Run ``xtb --gfn 2 --alpb water --opt <opt_level>``; returns ``True`` if it timed out."""
    cmd = [str(xtb_bin), xyz_name, "--gfn", "2", "--alpb", "water", "--chrg", str(int(charge))]
    cmd.extend(["--opt", opt_level, "--parallel", "1"])
    if input_file:
        cmd.extend(["--input", input_file])
    try:
        subprocess.run(
            cmd,
            cwd=work_dir,
            capture_output=True,
            text=True,
            check=False,
            env=xtb_worker_env(),
            timeout=float(timeout_s),
        )
    except subprocess.TimeoutExpired:
        return True
    return False


def match_heavy_atoms_to_reference(
    src_noh: Chem.Mol,
    tgt_noh: Chem.Mol,
) -> tuple[int, ...]:
    """Return tuple mapping ``tgt_idx -> src_idx`` using exact graph then single-bond skeleton."""
    match = src_noh.GetSubstructMatch(tgt_noh)
    if len(match) == tgt_noh.GetNumAtoms():
        return tuple(int(i) for i in match)
    src_sk = Chem.Mol(src_noh)
    tgt_sk = Chem.Mol(tgt_noh)
    for m in (src_sk, tgt_sk):
        for b in m.GetBonds():
            b.SetBondType(Chem.BondType.SINGLE)
            b.SetIsAromatic(False)
        for a in m.GetAtoms():
            a.SetFormalCharge(0)
            a.SetIsAromatic(False)
    match = src_sk.GetSubstructMatch(tgt_sk)
    if len(match) != tgt_noh.GetNumAtoms():
        msg = (
            f"Heavy-atom graph mismatch: src={src_noh.GetNumAtoms()} vs tgt={tgt_noh.GetNumAtoms()}"
        )
        raise ValueError(msg)
    return tuple(int(i) for i in match)


def project_heavy_coords_to_smiles_template(
    mol_3d: Chem.Mol,
    expected_smiles: str,
) -> Chem.Mol:
    """Transfer heavy-atom 3D coordinates onto canonical ``expected_smiles`` formal-charge graph."""
    tmpl = Chem.MolFromSmiles(expected_smiles)
    if tmpl is None:
        msg = f"Invalid expected SMILES: {expected_smiles!r}"
        raise ValueError(msg)
    tgt_noh = Chem.RemoveAllHs(tmpl)
    src_noh = Chem.RemoveAllHs(Chem.Mol(mol_3d))
    match = match_heavy_atoms_to_reference(src_noh, tgt_noh)
    src_conf = src_noh.GetConformer()
    new_conf = Chem.Conformer(tgt_noh.GetNumAtoms())
    for tgt_i, src_i in enumerate(match):
        p = src_conf.GetAtomPosition(src_i)
        new_conf.SetAtomPosition(tgt_i, Point3D(p.x, p.y, p.z))
    tgt_noh.RemoveAllConformers()
    tgt_noh.AddConformer(new_conf, assignId=True)
    Chem.AssignStereochemistryFrom3D(tgt_noh)
    return tgt_noh


def prepare_ph48_ligand_3d(
    smiles: str,
    lig_mol_3d: Chem.Mol,
) -> tuple[Chem.Mol, tuple[int, ...], NDArray[np.float64], int]:
    """Map heavy-atom 3D coordinates onto pH 4.8 protonated graph and optimize H coordinates."""
    mol_ph48, q_ph48, _ = protonate_ligand_ph48(smiles)
    src_noh = Chem.RemoveAllHs(Chem.Mol(lig_mol_3d))
    tgt_noh = Chem.RemoveAllHs(Chem.Mol(mol_ph48))
    match = match_heavy_atoms_to_reference(src_noh, tgt_noh)

    src_conf = src_noh.GetConformer()
    new_conf = Chem.Conformer(tgt_noh.GetNumAtoms())
    for tgt_i, src_i in enumerate(match):
        p = src_conf.GetAtomPosition(src_i)
        new_conf.SetAtomPosition(tgt_i, Point3D(p.x, p.y, p.z))
    tgt_noh.RemoveAllConformers()
    tgt_noh.AddConformer(new_conf, assignId=True)

    mol_h = Chem.AddHs(tgt_noh, addCoords=True)
    mp = rdForceFieldHelpers.MMFFGetMoleculeProperties(mol_h, mmffVariant="MMFF94s")
    if mp is not None:
        ff = rdForceFieldHelpers.MMFFGetMoleculeForceField(mol_h, mp)
        if ff is not None:
            for a in mol_h.GetAtoms():
                if a.GetAtomicNum() > 1:
                    ff.AddFixedPoint(a.GetIdx())
            ff.Minimize(maxIts=100)

    c_h = mol_h.GetConformer()
    nums = tuple(int(a.GetAtomicNum()) for a in mol_h.GetAtoms())
    xyz = np.array(
        [
            [c_h.GetAtomPosition(i).x, c_h.GetAtomPosition(i).y, c_h.GetAtomPosition(i).z]
            for i in range(mol_h.GetNumAtoms())
        ],
        dtype=np.float64,
    )
    return mol_h, nums, xyz, int(q_ph48)


def format_index_ranges(indices_1idx: Sequence[int]) -> str:
    """Compact sorted 1-based integers into ``xtb`` range syntax (e.g. ``1-12,15``)."""
    uniq = sorted({int(x) for x in indices_1idx if int(x) >= 1})
    if not uniq:
        return ""
    parts: list[str] = []
    start = prev = uniq[0]
    for val in uniq[1:]:
        if val == prev + 1:
            prev = val
        else:
            parts.append(f"{start}-{prev}" if prev > start else str(start))
            start = prev = val
    parts.append(f"{start}-{prev}" if prev > start else str(start))
    return ",".join(parts)


def write_xtb_embedding_files(
    work_dir: Path,
    mm_xyz_ang: NDArray[np.float64],
    mm_charges_e: NDArray[np.float64],
    eps_emb: float,
    *,
    mm_atomic_numbers: Sequence[int] | None = None,
    mm_elements: Sequence[str] | None = None,
) -> str:
    """Write dielectric-screened point-charge file ``pcharge`` and return ``$embedding`` block.

    When ``mm_atomic_numbers`` (preferred; safe against Amber atom names like ``CA``/``CD``) or
    ``mm_elements`` is supplied, emits the 5th-column element symbol (``q x y z elem``) so
    ``xtb`` applies element-specific Klopman-Ohno hardness damping instead of defaulting to ``N``.
    """
    if len(mm_charges_e) == 0 or eps_emb <= 0.0:
        return ""
    if mm_atomic_numbers is not None and mm_elements is not None:
        msg = "Specify either mm_atomic_numbers or mm_elements, not both."
        raise ValueError(msg)

    elem_col: list[str] | None = None
    if mm_atomic_numbers is not None:
        if len(mm_atomic_numbers) != len(mm_charges_e):
            raise ValueError(
                f"mm_atomic_numbers length {len(mm_atomic_numbers)} != {len(mm_charges_e)}"
            )
        elem_col = [sym_for_z(int(z)) for z in mm_atomic_numbers]
    elif mm_elements is not None:
        if len(mm_elements) != len(mm_charges_e):
            raise ValueError(f"mm_elements length {len(mm_elements)} != {len(mm_charges_e)}")
        elem_col = [str(el).strip() for el in mm_elements]

    q_eff = mm_charges_e / float(eps_emb)
    lines = [str(len(q_eff))]
    for i, (q, (x, y, z)) in enumerate(zip(q_eff, mm_xyz_ang, strict=True)):
        base = f"{float(q):14.8f} {float(x):14.8f} {float(y):14.8f} {float(z):14.8f}"
        lines.append(f"{base} {elem_col[i]}" if elem_col is not None else base)
    (work_dir / "pcharge").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return "$embedding\n   interface=orca\n   input=pcharge\n$end\n"


def redistribute_boundary_charges_intra_residue(
    coords_ang: NDArray[np.float64],
    charges_e: NDArray[np.float64],
    atomic_numbers: Sequence[int],
    residue_keys: Sequence[tuple[Any, ...]],
    cap_coords_ang: NDArray[np.float64],
    *,
    cap_cutoff_ang: float = DEFAULT_BOUNDARY_CAP_CUTOFF_ANG,
) -> tuple[NDArray[np.float64], NDArray[np.float64], tuple[int, ...]]:
    """Drop outer MM atoms ``< cap_cutoff_ang`` from H-caps and conserve charge intra-residue."""
    n_in = len(charges_e)
    if n_in == 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0,), dtype=np.float64), ()
    if len(coords_ang) != n_in or len(atomic_numbers) != n_in or len(residue_keys) != n_in:
        raise ValueError("Mismatched lengths across coords_ang, charges_e, atomic_numbers, keys.")

    if len(cap_coords_ang) > 0:
        min_cap_d = np.min(
            np.linalg.norm(coords_ang[:, None, :] - cap_coords_ang[None, :, :], axis=2), axis=1
        )
    else:
        min_cap_d = np.full(n_in, np.inf, dtype=np.float64)

    groups: dict[tuple[Any, ...], list[int]] = {}
    for idx, rkey in enumerate(residue_keys):
        groups.setdefault(rkey, []).append(idx)

    kept_idx: list[int] = []
    kept_q: list[float] = []
    orphans: list[tuple[NDArray[np.float64], float]] = []
    for idxs in groups.values():
        dropped = [i for i in idxs if float(min_cap_d[i]) < cap_cutoff_ang]
        kept = [i for i in idxs if float(min_cap_d[i]) >= cap_cutoff_ang]
        dq_rem = sum(float(charges_e[i]) for i in dropped)
        if kept:
            local_q = [float(charges_e[i]) for i in kept]
            if dropped and abs(dq_rem) > 0.0:
                heavy = [k for k, i in enumerate(kept) if int(atomic_numbers[i]) > 1]
                targets = heavy if heavy else list(range(len(kept)))
                delta = dq_rem / float(len(targets))
                for k in targets:
                    local_q[k] += delta
            kept_idx.extend(kept)
            kept_q.extend(local_q)
        elif abs(dq_rem) > 1e-12:
            orphans.append((np.mean(coords_ang[dropped], axis=0), dq_rem))

    if not kept_idx:
        if orphans:
            raise ValueError(
                "Cannot conserve removed boundary charge: zero surviving outer MM atoms."
            )
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0,), dtype=np.float64), ()

    out_xyz, out_q = coords_ang[kept_idx].copy(), np.asarray(kept_q, dtype=np.float64)
    out_z = tuple(int(atomic_numbers[i]) for i in kept_idx)
    heavy_mask = np.array([z > 1 for z in out_z], dtype=bool)
    for centroid, dq_rem in orphans:
        dists = np.linalg.norm(out_xyz - centroid[None, :], axis=1)
        shell = (dists <= 4.5) & heavy_mask
        shell = shell if np.any(shell) else (dists <= 4.5)
        if np.any(shell):
            out_q[shell] += dq_rem / float(np.count_nonzero(shell))
        else:
            cand_idx = np.flatnonzero(heavy_mask) if np.any(heavy_mask) else np.arange(len(out_q))
            out_q[int(cand_idx[int(np.argmin(dists[cand_idx]))])] += dq_rem
    return out_xyz, out_q, out_z
