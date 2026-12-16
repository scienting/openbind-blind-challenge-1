# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Canonical 7H2O reference loading, protease unit detection, and sequence-based alignment."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gemmi
import numpy as np

from scienting.openbind1.structure_analysis.geometry import FloatArray, kabsch_superpose
from scienting.openbind1.structure_analysis.types import (
    CANONICAL_NS2B_RANGE,
    CANONICAL_NS3_RANGE,
    CATALYTIC_TRIAD_RESIDUES,
    KABSCH_INLIER_CUTOFF_A,
    KABSCH_MIN_INLIERS,
    MIN_NS2B_ALIGNED_RESIDUES,
    MIN_NS2B_SEQ_IDENTITY_PCT,
    MIN_NS3_ALIGNED_RESIDUES,
    MIN_NS3_SEQ_IDENTITY_PCT,
    ORTHOSTERIC_POCKET_RESIDUES,
    AlignmentTransform,
    StructureAnalysisError,
)


def select_best_altloc_heavy_atoms(
    residue: gemmi.Residue,
    preferred_altloc: str | None = None,
) -> dict[str, tuple[FloatArray, str, float, float]]:
    """Select one conformer per heavy atom, optionally preferring ``preferred_altloc``.

    When ``preferred_altloc`` is set (e.g. matching a split-conformer PanDDA ligand), each heavy
    atom independently prioritizes: (1) exact match ``alt == preferred_altloc``, (2) unsplit
    shared atom ``alt == ""``, then (3) highest-occupancy conformer with tie-break
    ``(alt == "", alt == "A")``. Per-atom fallback prevents dropping split sidechains when
    backbone atoms are unsplit (``alt == ""``) and the sidechain lacks ``preferred_altloc``.

    Args:
        residue: Gemmi residue (protein or ligand).
        preferred_altloc: Optional altloc identifier (e.g. ``"A"``, ``"B"``) to prioritize.

    Returns:
        Mapping ``atom_name -> (xyz_a, element_upper, b_iso_a2, occupancy)``.
    """
    pref = preferred_altloc.strip().upper() if preferred_altloc else ""
    best: dict[str, tuple[tuple[int, float, bool, bool], FloatArray, str, float, float]] = {}
    for atom in residue:
        if atom.element.name == "H":
            continue
        name = atom.name.strip()
        alt = "" if atom.altloc == "\x00" else atom.altloc.strip().upper()
        occ = float(atom.occ)
        xyz = np.array([atom.pos.x, atom.pos.y, atom.pos.z], dtype=np.float64)
        elem = atom.element.name.upper()
        b_iso = float(atom.b_iso)
        pref_rank = (2 if alt == pref else (1 if alt == "" else 0)) if pref else 0
        key_new = (pref_rank, occ, alt == "", alt == "A")
        prev = best.get(name)
        if prev is None or key_new > prev[0]:
            best[name] = (key_new, xyz, elem, b_iso, occ)
    return {name: (xyz, elem, b_iso, occ) for name, (_, xyz, elem, b_iso, occ) in best.items()}


def residue_has_altloc(residue: gemmi.Residue) -> bool:
    """Return ``True`` if any heavy atom in the residue carries multiple conformers."""
    seen: dict[str, set[str]] = {}
    for atom in residue:
        if atom.element.name == "H":
            continue
        alt = atom.altloc if atom.altloc != "\x00" else ""
        seen.setdefault(atom.name.strip(), set()).add(alt)
    return any(len(alts) > 1 for alts in seen.values())


@dataclass(frozen=True, slots=True)
class ReferenceFrame7H2O:
    """Canonical ``7H2O.pdb`` receptor reference coordinates and ontologies."""

    seq_a: str
    seq_b: str
    ca_a: dict[int, FloatArray]
    ca_b: dict[int, FloatArray]
    heavy_atoms: dict[tuple[str, int], dict[str, FloatArray]]
    tyr161_oh: FloatArray
    asp129_od_centroid: FloatArray
    orthosteric_centroid: FloatArray
    triad_centroid: FloatArray


def load_reference_7h2o(ref_pdb_path: Path) -> ReferenceFrame7H2O:
    """Load canonical ``7H2O.pdb`` (195 aa, Chains A:50-88 and B:16-171).

    Raises:
        StructureAnalysisError: If ``ref_pdb_path`` is missing or lacks canonical residues.
    """
    if not ref_pdb_path.is_file():
        msg = f"Canonical 7H2O reference PDB not found: {ref_pdb_path}"
        raise StructureAnalysisError(msg)

    st = gemmi.read_structure(str(ref_pdb_path))
    model = st[0]
    a_start, a_end = CANONICAL_NS2B_RANGE
    b_start, b_end = CANONICAL_NS3_RANGE

    res_a = {r.seqid.num: r for r in model["A"] if r.seqid.num is not None}
    res_b = {r.seqid.num: r for r in model["B"] if r.seqid.num is not None}
    seq_a = gemmi.one_letter_code([res_a[n].name for n in range(a_start, a_end + 1)])
    seq_b = gemmi.one_letter_code([res_b[n].name for n in range(b_start, b_end + 1)])

    ca_a: dict[int, FloatArray] = {}
    ca_b: dict[int, FloatArray] = {}
    heavy_atoms: dict[tuple[str, int], dict[str, FloatArray]] = {}

    for rnum in range(a_start, a_end + 1):
        amap = select_best_altloc_heavy_atoms(res_a[rnum])
        heavy_atoms[("A", rnum)] = {an: xyz for an, (xyz, _, _, _) in amap.items()}
        ca_a[rnum - a_start] = heavy_atoms[("A", rnum)]["CA"]

    for rnum in range(b_start, b_end + 1):
        amap = select_best_altloc_heavy_atoms(res_b[rnum])
        heavy_atoms[("B", rnum)] = {an: xyz for an, (xyz, _, _, _) in amap.items()}
        ca_b[rnum - b_start] = heavy_atoms[("B", rnum)]["CA"]

    tyr161_oh = heavy_atoms[("B", 161)]["OH"]
    asp129_od = 0.5 * (heavy_atoms[("B", 129)]["OD1"] + heavy_atoms[("B", 129)]["OD2"])
    ortho_pts = np.array(
        [heavy_atoms[k]["CA"] for k in sorted(ORTHOSTERIC_POCKET_RESIDUES)], dtype=np.float64
    )
    triad_pts = np.array(
        [heavy_atoms[k]["CA"] for k in sorted(CATALYTIC_TRIAD_RESIDUES)], dtype=np.float64
    )

    return ReferenceFrame7H2O(
        seq_a=seq_a,
        seq_b=seq_b,
        ca_a=ca_a,
        ca_b=ca_b,
        heavy_atoms=heavy_atoms,
        tyr161_oh=tyr161_oh,
        asp129_od_centroid=asp129_od,
        orthosteric_centroid=np.mean(ortho_pts, axis=0),
        triad_centroid=np.mean(triad_pts, axis=0),
    )


def align_chain_to_ref(
    ref_seq: str,
    poly_residues: list[gemmi.Residue],
) -> tuple[dict[int, gemmi.Residue], float]:
    """Align a polymer residue list to a canonical reference sequence via 3-letter BLOSUM62."""
    tgt_seq = gemmi.one_letter_code([r.name for r in poly_residues])
    # gemmi.AlignmentScoring('b') encodes the 20 standard 3-letter residue codes ('ALA'..'VAL');
    # expanding 1-letter strings ensures the true BLOSUM62 matrix is engaged (including MSE->MET).
    ref_3 = gemmi.expand_one_letter_sequence(ref_seq, gemmi.ResidueKind.AA)
    tgt_3 = gemmi.expand_one_letter_sequence(tgt_seq, gemmi.ResidueKind.AA)
    scoring = gemmi.AlignmentScoring("b")
    aln = gemmi.align_string_sequences(ref_3, tgt_3, [], scoring)
    mapping: dict[int, gemmi.Residue] = {}
    i_ref = 0
    i_tgt = 0
    for token in re.findall(r"(\d+)([MID])", aln.cigar_str()):
        count = int(token[0])
        op = token[1]
        if op == "M":
            for _ in range(count):
                if count >= 3:
                    mapping[i_ref] = poly_residues[i_tgt]
                i_ref += 1
                i_tgt += 1
        elif op == "I":
            i_ref += count
        else:
            i_tgt += count
    ident = (
        100.0
        * sum(1 for k, res in mapping.items() if gemmi.one_letter_code([res.name]) == ref_seq[k])
        / float(len(ref_seq))
    )
    return mapping, ident


def find_protease_units(st: gemmi.Structure, ref: ReferenceFrame7H2O) -> list[dict[str, Any]]:
    """Locate all NS2B-NS3 protease units (unlinked heterodimers or single-chain constructs)."""
    model = st[0]
    ns3_list: list[
        tuple[str, dict[int, gemmi.Residue], dict[int, gemmi.Residue] | None, float]
    ] = []
    ns2b_list: list[tuple[str, dict[int, gemmi.Residue], float]] = []

    for ch in model:
        poly = [r for r in ch if gemmi.find_tabulated_residue(r.name).is_amino_acid()]
        if len(poly) < MIN_NS2B_ALIGNED_RESIDUES:
            continue
        m_b, id_b = align_chain_to_ref(ref.seq_b, poly)
        if id_b >= MIN_NS3_SEQ_IDENTITY_PCT and len(m_b) >= MIN_NS3_ALIGNED_RESIDUES:
            used_ids = {id(r) for r in m_b.values()}
            rem = [r for r in poly if id(r) not in used_ids]
            linked_m_a: dict[int, gemmi.Residue] | None = None
            if len(rem) >= MIN_NS2B_ALIGNED_RESIDUES:
                m_a_rem, id_a_rem = align_chain_to_ref(ref.seq_a, rem)
                if (
                    id_a_rem >= MIN_NS2B_SEQ_IDENTITY_PCT
                    and len(m_a_rem) >= MIN_NS2B_ALIGNED_RESIDUES
                ):
                    linked_m_a = m_a_rem
            ns3_list.append((ch.name, m_b, linked_m_a, id_b))
        else:
            m_a_cand, id_a = align_chain_to_ref(ref.seq_a, poly)
            if id_a >= MIN_NS2B_SEQ_IDENTITY_PCT and len(m_a_cand) >= MIN_NS2B_ALIGNED_RESIDUES:
                ns2b_list.append((ch.name, m_a_cand, id_a))

    units: list[dict[str, Any]] = []
    for ch_b, m_b, linked_m_a, id_b in ns3_list:
        ch_a: str | None
        unit_m_a: dict[int, gemmi.Residue]
        if linked_m_a is not None:
            ch_a, unit_m_a = ch_b, linked_m_a
        else:
            pts_b = [
                np.array([r["CA"][0].pos.x, r["CA"][0].pos.y, r["CA"][0].pos.z], dtype=np.float64)
                for r in m_b.values()
                if "CA" in r
            ]
            c_b = np.mean(pts_b, axis=0) if pts_b else None
            best_pair: tuple[str, dict[int, gemmi.Residue]] | None = None
            best_d = float("inf")
            for cand_ch, cand_m_a, _ in ns2b_list:
                pts_a = [
                    np.array(
                        [r["CA"][0].pos.x, r["CA"][0].pos.y, r["CA"][0].pos.z], dtype=np.float64
                    )
                    for r in cand_m_a.values()
                    if "CA" in r
                ]
                if not pts_a or c_b is None:
                    continue
                dist = float(np.linalg.norm(np.mean(pts_a, axis=0) - c_b))
                if dist < best_d:
                    best_d = dist
                    best_pair = (cand_ch, cand_m_a)
            ch_a, unit_m_a = best_pair if best_pair is not None else (None, {})
        units.append({"ch_a": ch_a, "ch_b": ch_b, "m_a": unit_m_a, "m_b": m_b, "id_b": id_b})
    return units


def align_unit_to_7h2o(
    *,
    pdb_id: str,
    source_dataset: str,
    unit_index: int,
    unit: dict[str, Any],
    ref: ReferenceFrame7H2O,
) -> tuple[AlignmentTransform, FloatArray, FloatArray]:
    """Compute outlier-trimmed Kabsch transform from a protease unit onto canonical ``7H2O``."""
    src_pts: list[FloatArray] = []
    ref_pts: list[FloatArray] = []
    for idx, q_xyz in ref.ca_a.items():
        res = unit["m_a"].get(idx)
        if res is not None and "CA" in res:
            p = res["CA"][0].pos
            src_pts.append(np.array([p.x, p.y, p.z], dtype=np.float64))
            ref_pts.append(q_xyz)
    for idx, q_xyz in ref.ca_b.items():
        res = unit["m_b"].get(idx)
        if res is not None and "CA" in res:
            p = res["CA"][0].pos
            src_pts.append(np.array([p.x, p.y, p.z], dtype=np.float64))
            ref_pts.append(q_xyz)

    p_arr = np.array(src_pts, dtype=np.float64)
    q_arr = np.array(ref_pts, dtype=np.float64)
    rot, trans, rmsd_a = kabsch_superpose(p_arr, q_arr)
    dists = np.linalg.norm((p_arr @ rot.T + trans) - q_arr, axis=1)
    inliers = dists <= KABSCH_INLIER_CUTOFF_A
    if int(np.count_nonzero(inliers)) >= KABSCH_MIN_INLIERS and not bool(np.all(inliers)):
        p_arr = p_arr[inliers]
        q_arr = q_arr[inliers]
        rot, trans, rmsd_a = kabsch_superpose(p_arr, q_arr)

    rot_tuple = (
        (float(rot[0, 0]), float(rot[0, 1]), float(rot[0, 2])),
        (float(rot[1, 0]), float(rot[1, 1]), float(rot[1, 2])),
        (float(rot[2, 0]), float(rot[2, 1]), float(rot[2, 2])),
    )
    trans_tuple = (float(trans[0]), float(trans[1]), float(trans[2]))
    xform = AlignmentTransform(
        pdb_id=pdb_id,
        source_dataset=source_dataset,
        unit_index=unit_index,
        chain_ns2b=unit["ch_a"],
        chain_ns3=str(unit["ch_b"]),
        ns3_seq_identity_pct=round(float(unit["id_b"]), 2),
        n_aligned_ca=int(p_arr.shape[0]),
        ca_rmsd_a=round(rmsd_a, 4),
        rot_matrix=rot_tuple,
        translation_a=trans_tuple,
    )
    return xform, rot, trans
