# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Reproducible PoseBusters v0.6.5 (redock, 27-check) ledger generators for archives and pools."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import tempfile
import zipfile
from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import gemmi
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

from scienting.openbind1 import scoring
from scienting.openbind1.postmortem.cofold_pool_io import (
    discover_and_verify_cofold_tarballs,
    read_tarballs_by_target,
)
from scienting.openbind1.postmortem.types import SCHEMA_VERSION, PostmortemError

_WATER_NAMES: frozenset[str] = frozenset({"HOH", "WAT", "DOD"})


def _sha256_file(path: Path) -> str:
    """Return streaming lowercase hex SHA-256 digest of ``path``."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _extract_protein_only_pdb(st: gemmi.Structure) -> str:
    """Return heavy-atom amino-acid-only receptor PDB mirroring ``validation/gates.py``."""
    if len(st) == 0:
        raise ValueError("Empty structure model encountered during protein extraction")
    prot = st.clone()
    prot.remove_alternative_conformations()
    prot.remove_hydrogens()
    for ch in list(prot[0]):
        for i in range(len(ch) - 1, -1, -1):
            std = scoring._std_aa_name(ch[i].name)
            if not gemmi.find_tabulated_residue(std).is_amino_acid():
                del ch[i]
            elif std != ch[i].name:
                ch[i].name = std
        if len(ch) == 0:
            prot[0].remove_chain(ch.name)
    return prot.make_pdb_string()


def _extract_ligand_explicit_conect(
    pdb_text: str, smiles: str, *, strict_formal_charge: bool = True
) -> Chem.Mol:
    """Extract ligand preserving explicit PDB CONECT topology (matching ``validation/gates.py``)."""
    lig_and_conect = [
        ln
        for ln in pdb_text.splitlines()
        if (
            ln.startswith(("HETATM", "ATOM  "))
            and len(ln) >= 22
            and ln[17:20].strip().upper() == "LIG"
        )
        or ln.startswith("CONECT")
    ]
    if not lig_and_conect:
        raise ValueError("No LIG atoms found in PDB text")
    has_conect = any(ln.startswith("CONECT") for ln in lig_and_conect)
    block = "\n".join([*lig_and_conect, "END"]) + "\n"
    raw_lig = Chem.MolFromPDBBlock(block, sanitize=False, removeHs=True, proximityBonding=False)
    tmpl_raw = Chem.MolFromSmiles(smiles)
    if raw_lig is None or tmpl_raw is None:
        raise ValueError("Failed to parse ligand PDB block or expected SMILES")
    tmpl = Chem.RemoveAllHs(tmpl_raw)
    if raw_lig.GetNumHeavyAtoms() != tmpl.GetNumHeavyAtoms():
        raise ValueError(
            f"Ligand heavy-atom count mismatch: PDB={raw_lig.GetNumHeavyAtoms()} "
            f"vs SMILES={tmpl.GetNumHeavyAtoms()}"
        )
    if raw_lig.GetNumHeavyAtoms() > 1 and not has_conect:
        raise ValueError("Explicit-CONECT records missing for multi-atom ligand PDB")
    pdb_charges = sorted(
        (a.GetSymbol(), int(a.GetFormalCharge()))
        for a in raw_lig.GetAtoms()
        if a.GetAtomicNum() > 1 and a.GetFormalCharge() != 0
    )
    exp_charges = sorted(
        (a.GetSymbol(), int(a.GetFormalCharge()))
        for a in tmpl.GetAtoms()
        if a.GetAtomicNum() > 1 and a.GetFormalCharge() != 0
    )
    if strict_formal_charge and pdb_charges != exp_charges:
        raise ValueError(
            f"Ligand formal-charge mismatch: PDB={pdb_charges} vs SMILES={exp_charges}"
        )
    exp_heavy_bonds = sum(
        1
        for b in tmpl.GetBonds()
        if b.GetBeginAtom().GetAtomicNum() > 1 and b.GetEndAtom().GetAtomicNum() > 1
    )
    conect_heavy_bonds = sum(
        1
        for b in raw_lig.GetBonds()
        if b.GetBeginAtom().GetAtomicNum() > 1 and b.GetEndAtom().GetAtomicNum() > 1
    )
    if conect_heavy_bonds != exp_heavy_bonds:
        raise ValueError(
            f"Ligand heavy-bond count mismatch: CONECT={conect_heavy_bonds} "
            f"vs SMILES={exp_heavy_bonds}"
        )
    raw_atom_charges = [int(a.GetFormalCharge()) for a in raw_lig.GetAtoms()]
    allchem: Any = AllChem
    lig_bo = allchem.AssignBondOrdersFromTemplate(tmpl, raw_lig)
    if not strict_formal_charge and pdb_charges != exp_charges:
        # Preserve valid PDB pH-4.8 charges (e.g. historical S5 [nH+]) so SanitizeMol rejects
        # valence-breaking corrupt charges while allowing valid protonation states through PB-27.
        for idx, q in enumerate(raw_atom_charges):
            if q != 0 and lig_bo.GetAtomWithIdx(idx).GetFormalCharge() != q:
                lig_bo.GetAtomWithIdx(idx).SetFormalCharge(q)
    Chem.SanitizeMol(lig_bo)
    return Chem.RemoveAllHs(lig_bo)


def _pb27_worker(task: tuple[str, str, str, bool]) -> dict[str, Any]:
    """Run PoseBusters redock (27 non-RMSD checks) on one PDB complex inside a worker."""
    from scienting.openbind1.validation.gates import _run_posebusters_dock

    rdlogger: Any = RDLogger
    rdlogger.DisableLog("rdApp.warning")
    tid, smiles, pdb_text, strict_fc = task
    st = gemmi.read_pdb_string(pdb_text)
    try:
        lig_mol = _extract_ligand_explicit_conect(pdb_text, smiles, strict_formal_charge=strict_fc)
    except Exception as exc:
        return {
            "target_id": tid,
            "pb_pass": False,
            "pb_n_fail": 1,
            "pb_failed_checks": f"explicit_conect_topology_failed:{exc}",
        }
    prot_pdb_str = _extract_protein_only_pdb(st)
    with tempfile.TemporaryDirectory(prefix="pb27_audit_") as tmpdir:
        prot_path = Path(tmpdir) / f"{tid}_prot.pdb"
        prot_path.write_text(prot_pdb_str, encoding="utf-8")
        pb_pass, pb_n_fail, pb_failed_checks = _run_posebusters_dock(
            lig_mol, prot_path, expected_smiles=smiles
        )
    return {
        "target_id": tid,
        "pb_pass": bool(pb_pass),
        "pb_n_fail": int(pb_n_fail),
        "pb_failed_checks": str(pb_failed_checks),
    }


def _display_archive_label(archive_zip: Path) -> str:
    """Return repo-relative POSIX label slicing from the rightmost ``results`` segment."""
    parts = archive_zip.parts
    if "results" in parts:
        idx = len(parts) - 1 - parts[::-1].index("results")
        return "/".join(parts[idx:])
    return archive_zip.name


def _require_posebusters_version() -> str:
    """Ensure ``posebusters`` is installed in the active environment and return its version."""
    if importlib.util.find_spec("posebusters") is None:
        msg = (
            "PoseBusters is not installed in the active environment. "
            "Run with the physics environment: "
            "`pixi run -e physics python scripts/run_postmortem_analysis.py "
            "--write-s5-pb27-audit --pb27-only`."
        )
        raise PostmortemError(msg)
    import posebusters  # Lazy import: unavailable in minimal default environment.

    return str(getattr(posebusters, "__version__", "unknown"))


def run_archive_pb27_audit(
    *,
    archive_zip: Path,
    target_smiles: Mapping[str, str],
    out_json: Path,
    workers: int = 8,
    strict_formal_charge: bool = False,
) -> dict[str, Any]:
    """Run PoseBusters v0.6.5 ``redock`` (27 non-RMSD checks) across a 400-target PDB archive."""
    pb_version = _require_posebusters_version()
    if not archive_zip.is_file():
        raise PostmortemError(f"Release archive not found for PB-27 audit: {archive_zip}")
    tasks: list[tuple[str, str, str, bool]] = []
    with zipfile.ZipFile(archive_zip, "r") as zf:
        members = set(zf.namelist())
        for tid in sorted(target_smiles):
            mname = f"{tid}.pdb"
            if mname not in members:
                raise PostmortemError(f"Missing {mname} in archive {archive_zip.name}")
            pdb_s = zf.read(mname).decode("utf-8", errors="replace")
            tasks.append((tid, target_smiles[tid], pdb_s, strict_formal_charge))
    if workers <= 1:
        rows = [_pb27_worker(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(_pb27_worker, tasks))
    rows.sort(key=lambda r: str(r["target_id"]))
    n_pass = sum(1 for r in rows if r["pb_pass"])
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "archive": _display_archive_label(archive_zip),
        "archive_sha256": _sha256_file(archive_zip),
        "archive_bytes": int(archive_zip.stat().st_size),
        "posebusters_version": pb_version,
        "posebusters_config": "redock",
        "n_checks_per_complex": 27,
        "n_total": len(rows),
        "n_pb27_pass": n_pass,
        "n_pb27_fail": len(rows) - n_pass,
        "per_target": rows,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def _cofold_pb27_target_worker(
    task: tuple[str, str, list[tuple[str, str, bytes]]],
) -> list[dict[str, Any]]:
    """Run PoseBusters v0.6.5 redock on all 20 raw co-fold CIFs for one target."""
    import numpy as np
    import pandas as pd
    from posebusters import PoseBusters

    from scienting.openbind1.validation.gates import (
        _build_smiles_3d_template,
        _prepare_3d_mol_for_posebusters,
    )

    rdlogger: Any = RDLogger
    rdlogger.DisableLog("rdApp.warning")
    tid, smiles, entries = task
    tmpl_3d = _build_smiles_3d_template(smiles)
    if tmpl_3d is None:
        return [
            {
                "target_id": tid,
                "engine": eng,
                "pose_tag": ptag,
                "extract_ok": False,
                "pb_pass": False,
                "pb_n_fail": 1,
                "pb_failed_checks": "posebusters_template_embed_failed",
            }
            for eng, ptag, _ in entries
        ]

    buster = PoseBusters(config="redock")
    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="cofold_pb27_") as tmpdir:
        prot_path = Path(tmpdir) / "prot.pdb"
        for eng, ptag, cif_bytes in entries:
            try:
                st = gemmi.make_structure_from_block(
                    gemmi.cif.read_string(cif_bytes.decode("utf-8", errors="replace")).sole_block()
                )
                if len(st) == 0:
                    raise ValueError("Empty CIF model encountered")
                comp_id = next(
                    (
                        str(res.name)
                        for ch in st[0]
                        for res in ch
                        if not scoring._is_aa(res) and res.name.upper() not in _WATER_NAMES
                    ),
                    None,
                )
                if comp_id is None:
                    raise ValueError("No ligand residue found in raw CIF")
                lig_mol, _ = scoring.extract_ligand_mol_from_structure(st, comp_id, smiles)
                lig_3d = _prepare_3d_mol_for_posebusters(lig_mol)
                prot_path.write_text(_extract_protein_only_pdb(st), encoding="utf-8")
            except (ValueError, RuntimeError) as exc:
                rows.append(
                    {
                        "target_id": tid,
                        "engine": eng,
                        "pose_tag": ptag,
                        "extract_ok": False,
                        "pb_pass": False,
                        "pb_n_fail": 1,
                        "pb_failed_checks": f"extract_failed:{type(exc).__name__}",
                    }
                )
                continue
            try:
                df = buster.bust([lig_3d], tmpl_3d, str(prot_path))
                row0 = df.iloc[0]
                failed = [
                    str(col)
                    for col in df.columns
                    if "rmsd" not in str(col).lower()
                    and (
                        bool(pd.isna(row0[col]))
                        or (isinstance(row0[col], bool | np.bool_) and not bool(row0[col]))
                    )
                ]
                rows.append(
                    {
                        "target_id": tid,
                        "engine": eng,
                        "pose_tag": ptag,
                        "extract_ok": True,
                        "pb_pass": len(failed) == 0,
                        "pb_n_fail": len(failed),
                        "pb_failed_checks": ";".join(failed),
                    }
                )
            except Exception as exc:
                rows.append(
                    {
                        "target_id": tid,
                        "engine": eng,
                        "pose_tag": ptag,
                        "extract_ok": True,
                        "pb_pass": False,
                        "pb_n_fail": 1,
                        "pb_failed_checks": f"posebusters_runtime_error:{type(exc).__name__}",
                    }
                )
    return rows


def run_cofold_pool_pb27_audit(
    *,
    cofold_chunks_dir: Path,
    cofold_sha256sums: Path,
    target_smiles: Mapping[str, str],
    out_json: Path,
    workers: int = 8,
) -> dict[str, Any]:
    """Run PoseBusters v0.6.5 ``redock`` across all 5,560 raw co-fold CIFs and save ledger."""
    pb_version = _require_posebusters_version()
    verified = discover_and_verify_cofold_tarballs(
        cofold_chunks_dir, cofold_sha256sums, require=True
    )
    if verified is None:
        raise PostmortemError("Failed to verify raw co-fold tarballs for PB-27 audit")
    tar_paths, digests = verified
    by_target = read_tarballs_by_target(tar_paths, set(target_smiles))
    tasks = [
        (tid, target_smiles[tid], [(e, p, b) for e, p, b, _ in by_target[tid]])
        for tid in sorted(by_target)
    ]
    rows: list[dict[str, Any]] = []
    if workers <= 1:
        for t in tasks:
            rows.extend(_cofold_pb27_target_worker(t))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for batch in pool.map(_cofold_pb27_target_worker, tasks):
                rows.extend(batch)
    rows.sort(key=lambda r: (str(r["target_id"]), str(r["engine"]), str(r["pose_tag"])))
    n_pass = sum(1 for r in rows if r["pb_pass"])
    n_ext_ok = sum(1 for r in rows if r["extract_ok"])
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "cofold_tarballs_sha256": digests,
        "posebusters_version": pb_version,
        "posebusters_config": "redock",
        "n_checks_per_complex": 27,
        "n_targets": len(tasks),
        "n_total": len(rows),
        "n_extract_ok": n_ext_ok,
        "n_pb27_pass": n_pass,
        "n_pb27_fail": len(rows) - n_pass,
        "per_pose": rows,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    # Compact single-line entries under per_pose keep the 5,560-pose JSON small and diff-friendly.
    out_json.write_text(json.dumps(payload, separators=(",", ":")) + "\n", encoding="utf-8")
    return payload
