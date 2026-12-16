# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Archive SHA-256 verification, PB-first F_flag, and zero-drift schema remap (DEF-504)."""

from __future__ import annotations

import hashlib
import tarfile
import zipfile
import zlib
from collections.abc import Mapping
from pathlib import Path

import gemmi
import numpy as np

from scienting.openbind1.scoring import _is_aa, _std_aa_name
from scienting.openbind1.stage0_audit.types import (
    ArchiveCheckResult,
    HardDefectFlags,
    SchemaRemapError,
    Stage0AuditError,
)
from scienting.openbind1.structure_analysis.alignment import (
    ReferenceFrame7H2O,
    align_chain_to_ref,
)
from scienting.openbind1.structure_analysis.types import (
    CANONICAL_NS2B_RANGE,
    CANONICAL_NS3_RANGE,
)

_NON_LIGAND_HETATMS: frozenset[str] = frozenset({"HOH", "WAT", "DOD", "ACE", "NME"})


def sha256_file(path: Path) -> str:
    """Compute streaming SHA-256 hex digest of a file without full RAM load."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_archive_container_crc(path: Path) -> bool:
    suffixes = [s.lower() for s in path.suffixes]
    if suffixes[-1:] == [".zip"]:
        try:
            with zipfile.ZipFile(path, "r") as zf:
                return zf.testzip() is None
        except (zipfile.BadZipFile, OSError):
            return False
    if suffixes[-2:] == [".tar", ".gz"] or (suffixes and suffixes[-1] in (".tgz", ".tar")):
        try:
            n_members = 0
            with tarfile.open(path, "r:*") as tf:
                for member in tf:
                    n_members += 1
                    if member.isfile():
                        fh = tf.extractfile(member)
                        if fh is not None:
                            while fh.read(1 << 20):
                                pass
            return n_members >= 1
        except (tarfile.TarError, EOFError, zlib.error, OSError):
            return False
    return True


def verify_archive_manifest(
    archive_specs: Mapping[str, tuple[Path, str | None]],
) -> tuple[list[ArchiveCheckResult], float]:
    """Verify existence, optional SHA-256 digest, and ZIP/TAR structural integrity (DEF-504).

    Args:
        archive_specs: Mapping ``name -> (path, expected_sha256_or_none)``.

    Returns:
        Tuple ``(results, pass_rate)`` where ``pass_rate == 1.0`` iff every archive passes.
    """
    if not archive_specs:
        msg = "archive_specs must contain at least one archive to verify"
        raise Stage0AuditError(msg)

    results: list[ArchiveCheckResult] = []
    for name, (path, expected_sha) in sorted(archive_specs.items()):
        if not path.is_file():
            results.append(
                ArchiveCheckResult(
                    name=name,
                    path=str(path),
                    exists=False,
                    sha256_actual=None,
                    sha256_expected=expected_sha,
                    crc_ok=False,
                    passed=False,
                )
            )
            continue

        actual_sha = sha256_file(path)
        sha_ok = expected_sha is None or actual_sha.lower() == expected_sha.strip().lower()
        crc_ok = _verify_archive_container_crc(path)
        results.append(
            ArchiveCheckResult(
                name=name,
                path=str(path),
                exists=True,
                sha256_actual=actual_sha,
                sha256_expected=expected_sha,
                crc_ok=crc_ok,
                passed=bool(sha_ok and crc_ok),
            )
        )

    pass_rate = float(sum(1 for r in results if r.passed)) / float(len(results))
    return results, pass_rate


def build_pb_first_flag_set(
    unlocked_defects: Mapping[str, HardDefectFlags],
) -> tuple[frozenset[str], frozenset[str], frozenset[str]]:
    """Build ``F_flag = F_flag_pb0 U F_flag_geom`` AFTER 400-target S10 PoseBusters (DEF-504).

    Guarantees that any unlocked target with ``HPD_geom == 0`` and ``PB == 0`` (e.g., a
    2.35 A C...C clash failing PoseBusters at 2.55 A) is captured in ``F_flag_pb0`` before
    selective tar extraction begins.
    """
    f_pb0: set[str] = set()
    f_geom: set[str] = set()
    for target_id, flags in sorted(unlocked_defects.items()):
        if flags.pb_all_pass is None:
            msg = (
                f"Target {target_id!r} lacks PoseBusters result; "
                "400-target S10 PoseBusters MUST run before F_flag construction (DEF-504)"
            )
            raise Stage0AuditError(msg)
        if not flags.pb_all_pass:
            f_pb0.add(target_id)
        if flags.hpd_geom:
            f_geom.add(target_id)
    return frozenset(f_pb0), frozenset(f_geom), frozenset(f_pb0 | f_geom)


def _residue_heavy_atom_count(residues: list[gemmi.Residue]) -> int:
    return sum(1 for res in residues for atom in res if atom.element.name.upper() not in ("H", "D"))


def _ca_centroid(rmap: dict[int, gemmi.Residue]) -> np.ndarray | None:
    pts = [
        [r["CA"][0].pos.x, r["CA"][0].pos.y, r["CA"][0].pos.z] for r in rmap.values() if "CA" in r
    ]
    return np.mean(np.array(pts, dtype=np.float64), axis=0) if pts else None


def remap_canonical_195aa_metadata(
    st: gemmi.Structure,
    ref: ReferenceFrame7H2O,
    *,
    strict_195aa: bool = True,
) -> tuple[gemmi.Structure, float]:
    """Remap chain IDs and residue numbers to canonical 195-aa 7H2O schema with 0.0 coord drift.

    Normalizes Amber AA names (``HID``/``HIE``/``HIP``/``CYX``/``ASH``/``GLH``/``LYN``) during
    polymer classification, excludes solvent and terminal caps (``HOH``/``ACE``/``NME``) from
    ligand Chain C, pairs NS2B to NS3 by spatial CA-centroid proximity, preserves crystal cell
    and space-group metadata, and enforces exact heavy-atom and canonical 195-aa residue parity.

    Raises:
        SchemaRemapError: If canonical alignment, 195-aa/heavy-atom parity, or zero-drift fails.
    """
    if len(st) == 0:
        msg = "Input structure has no models for canonical 195-aa metadata remapping"
        raise SchemaRemapError(msg)

    a_start, _ = CANONICAL_NS2B_RANGE
    b_start, _ = CANONICAL_NS3_RANGE

    st_norm = st.clone()
    poly_chains: list[list[gemmi.Residue]] = []
    lig_residues: list[gemmi.Residue] = []
    for ch in st_norm[0]:
        aa_res: list[gemmi.Residue] = []
        for res in ch:
            if _is_aa(res):
                res.name = _std_aa_name(res.name)
                aa_res.append(res)
            elif res.name.upper() not in _NON_LIGAND_HETATMS:
                lig_residues.append(res)
        if aa_res:
            poly_chains.append(aa_res)

    if not poly_chains:
        msg = "No polymer chains found during canonical 195-aa metadata remapping"
        raise SchemaRemapError(msg)

    best_b_map: dict[int, gemmi.Residue] = {}
    best_b_chain_idx = -1
    for idx, res_list in enumerate(poly_chains):
        m_b, _ = align_chain_to_ref(ref.seq_b, res_list)
        if len(m_b) > len(best_b_map):
            best_b_map = m_b
            best_b_chain_idx = idx
    if len(best_b_map) < 10:
        msg = f"Failed to align NS3 chain during canonical remapping (aligned={len(best_b_map)})"
        raise SchemaRemapError(msg)

    # Pair NS2B to NS3 by spatial proximity (preventing cross-dimer chimeras in 4-chain ASUs).
    c_b = _ca_centroid(best_b_map)
    best_a_map: dict[int, gemmi.Residue] = {}
    best_a_dist = float("inf")
    used_b_ids = {id(r) for r in best_b_map.values()}
    for idx, res_list in enumerate(poly_chains):
        rem = (
            [r for r in res_list if id(r) not in used_b_ids]
            if idx == best_b_chain_idx
            else res_list
        )
        if not rem:
            continue
        m_a, _ = align_chain_to_ref(ref.seq_a, rem)
        if not m_a:
            continue
        c_a = _ca_centroid(m_a)
        dist = float(np.linalg.norm(c_a - c_b)) if (c_a is not None and c_b is not None) else 0.0
        if len(m_a) > len(best_a_map) or (len(m_a) == len(best_a_map) and dist < best_a_dist):
            best_a_map = m_a
            best_a_dist = dist

    expected_a = len(ref.seq_a)
    expected_b = len(ref.seq_b)
    if strict_195aa and (len(best_a_map) != expected_a or len(best_b_map) != expected_b):
        msg = (
            f"Canonical 195-aa residue parity violated: "
            f"NS2B={len(best_a_map)}/{expected_a}, NS3={len(best_b_map)}/{expected_b}"
        )
        raise SchemaRemapError(msg)
    if not best_a_map:
        msg = "Missing NS2B cofactor (Chain A) during canonical metadata remapping"
        raise SchemaRemapError(msg)

    before_coords: list[tuple[float, float, float]] = []
    after_coords: list[tuple[float, float, float]] = []
    out_st = gemmi.Structure()
    out_st.name = st.name
    out_st.cell = st.cell
    out_st.spacegroup_hm = st.spacegroup_hm
    out_model = gemmi.Model(1)

    for ch_name, start_num, rmap in (("A", a_start, best_a_map), ("B", b_start, best_b_map)):
        ch_out = gemmi.Chain(ch_name)
        for offset_idx in sorted(rmap):
            src_res = rmap[offset_idx]
            dst_res = src_res.clone()
            dst_res.seqid = gemmi.SeqId(str(start_num + offset_idx))
            for a_src, a_dst in zip(src_res, dst_res, strict=True):
                before_coords.append((a_src.pos.x, a_src.pos.y, a_src.pos.z))
                after_coords.append((a_dst.pos.x, a_dst.pos.y, a_dst.pos.z))
            ch_out.add_residue(dst_res)
        out_model.add_chain(ch_out)

    if lig_residues:
        ch_c = gemmi.Chain("C")
        for l_idx, src_lig in enumerate(lig_residues, start=1):
            dst_lig = src_lig.clone()
            dst_lig.seqid = gemmi.SeqId(str(l_idx))
            for a_src, a_dst in zip(src_lig, dst_lig, strict=True):
                before_coords.append((a_src.pos.x, a_src.pos.y, a_src.pos.z))
                after_coords.append((a_dst.pos.x, a_dst.pos.y, a_dst.pos.z))
            ch_c.add_residue(dst_lig)
        out_model.add_chain(ch_c)

    out_st.add_model(out_model)

    in_heavy = _residue_heavy_atom_count([r for ch in poly_chains for r in ch] + lig_residues)
    out_heavy = _residue_heavy_atom_count([r for ch in out_st[0] for r in ch])
    if strict_195aa and in_heavy != out_heavy:
        msg = f"Heavy-atom count parity violated during remapping: in={in_heavy} vs out={out_heavy}"
        raise SchemaRemapError(msg)

    arr_before = np.array(before_coords, dtype=np.float64)
    arr_after = np.array(after_coords, dtype=np.float64)
    max_drift = float(np.max(np.abs(arr_after - arr_before))) if arr_before.size else 0.0
    if max_drift > 0.0:
        msg = f"Coordinate drift detected during metadata remapping: max_drift={max_drift:.3e} A"
        raise SchemaRemapError(msg)
    return out_st, max_drift
