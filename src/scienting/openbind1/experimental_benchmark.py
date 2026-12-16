# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Rigorous experimental benchmark, electron density, water network, and solvent analysis."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import gemmi
import numpy as np
import polars as pl
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

from scienting.openbind1.triage import (
    EXCLUDE_SOLVENTS_IONS,
    _count_defined_chiral_centers,
    _extract_ccd_descriptors,
    _get_polymer_chains,
    _load_structure,
)

COSOLVENT_CATEGORIES: dict[str, str] = {
    "DMS": "cosolvent",
    "IPA": "cosolvent",
    "EOH": "cosolvent",
    "SO4": "precipitant",
    "PO4": "buffer",
    "ACT": "buffer",
    "ACY": "buffer",
    "FMT": "buffer",
    "TRS": "buffer",
    "CIT": "buffer",
    "EDO": "cryoprotectant",
    "GOL": "cryoprotectant",
    "PEG": "cryoprotectant",
    "PGE": "cryoprotectant",
    "PG4": "cryoprotectant",
    "1PE": "cryoprotectant",
    "P6G": "cryoprotectant",
    "MPD": "cryoprotectant",
    "CL": "ion",
    "NA": "ion",
    "MG": "ion",
    "ZN": "ion",
    "CA": "ion",
    "K": "ion",
    "BR": "ion",
    "IOD": "ion",
    "NH4": "ion",
}

_PH_REGEX = re.compile(r"\bpH\s*[:=]?\s*(\d+(?:\.\d+)?)", re.IGNORECASE)
_CIGAR_TOKEN_RE = re.compile(r"(\d+)([MID])")

# Closed-state alignment & NS2B-hairpin engagement criteria (parity with structure_analysis).
_KABSCH_INLIER_CUTOFF_A: float = 5.0
_KABSCH_MIN_INLIERS: int = 100
_MAX_CLOSED_CA_RMSD_A: float = 1.5
_CLOSED_COFACTOR_MAX_ASP75_GLY82_CA_A: float = 10.0
_MIN_NS3_SEQ_IDENTITY_PCT: float = 40.0
_MIN_NS3_ALIGNED_RESIDUES: int = 100
_MIN_NS2B_SEQ_IDENTITY_PCT: float = 20.0
_MIN_NS2B_ALIGNED_RESIDUES: int = 15
_NS2B_HAIRPIN_RESNUMS: tuple[int, ...] = (81, 82, 83, 84, 85)
_NS2B_ANCHOR_RESNUM: int = 82
_NS3_ANCHOR_RESNUM: int = 75


def _align_poly_blosum62(
    ref_seq: str,
    poly_residues: list[gemmi.Residue],
) -> tuple[dict[int, gemmi.Residue], float]:
    """Align polymer residues to a reference sequence via 3-letter BLOSUM62."""
    tgt_seq = gemmi.one_letter_code([r.name for r in poly_residues])
    ref_3 = gemmi.expand_one_letter_sequence(ref_seq, gemmi.ResidueKind.AA)
    tgt_3 = gemmi.expand_one_letter_sequence(tgt_seq, gemmi.ResidueKind.AA)
    aln = gemmi.align_string_sequences(ref_3, tgt_3, [], gemmi.AlignmentScoring("b"))
    mapping: dict[int, gemmi.Residue] = {}
    i_ref = 0
    i_tgt = 0
    for count_s, op in _CIGAR_TOKEN_RE.findall(aln.cigar_str()):
        count = int(count_s)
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
        / float(max(len(ref_seq), 1))
    )
    return mapping, ident


def _kabsch_trimmed_transform(
    src_pts: np.ndarray,
    ref_pts: np.ndarray,
) -> tuple[gemmi.Transform, float]:
    """Compute outlier-trimmed proper Kabsch ``(Transform, rmsd_a)`` mapping ``src -> ref``."""

    def _fit(mob: np.ndarray, tgt: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        c_mob = np.mean(mob, axis=0)
        c_tgt = np.mean(tgt, axis=0)
        u_mat, _, vt_mat = np.linalg.svd((mob - c_mob).T @ (tgt - c_tgt))
        rot = vt_mat.T @ u_mat.T
        if float(np.linalg.det(rot)) < 0.0:
            vt_corr = vt_mat.copy()
            vt_corr[-1, :] *= -1.0
            rot = vt_corr.T @ u_mat.T
        trans = c_tgt - rot @ c_mob
        diff = (mob @ rot.T + trans) - tgt
        return rot, trans, float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))

    rot, trans, rmsd_a = _fit(src_pts, ref_pts)
    dists = np.linalg.norm((src_pts @ rot.T + trans) - ref_pts, axis=1)
    inliers = dists <= _KABSCH_INLIER_CUTOFF_A
    if int(np.count_nonzero(inliers)) >= _KABSCH_MIN_INLIERS and not bool(np.all(inliers)):
        rot, trans, rmsd_a = _fit(src_pts[inliers], ref_pts[inliers])

    tr = gemmi.Transform(
        gemmi.Mat33(rot.tolist()),
        gemmi.Vec3(float(trans[0]), float(trans[1]), float(trans[2])),
    )
    return tr, rmsd_a


def evaluate_conformation_state(
    st: gemmi.Structure,
    ref_ns2b: gemmi.Chain,
    ref_ns3: gemmi.Chain,
    *,
    primary_method: str,
    is_p4322: bool,
) -> tuple[str, float | None, gemmi.Transform | None]:
    """Classify protease conformation state via outlier-trimmed alignment and NS2B hairpin gate.

    Detects all NS2B-NS3 protease units (multi-copy heterodimers and single-chain linked
    constructs) via BLOSUM62 sequence alignment against ``29HN``, superposes via
    outlier-trimmed Kabsch, and requires both ``CA RMSD <= 1.5 A`` and engaged NS2B
    cofactor hairpin (ordered ``A:81-85`` and ``d(CA(B:Asp75), CA(A:Gly82)) < 10.0 A``)
    for ``closed_p4322`` / ``closed_other_sg`` parity with ``structure_analysis``.
    """
    if primary_method == "ELECTRON MICROSCOPY":
        return "cryo_em", None, None

    ref_a_res = [
        r
        for r in ref_ns2b
        if gemmi.find_tabulated_residue(r.name).is_amino_acid() and r.seqid.num is not None
    ]
    ref_b_res = [
        r
        for r in ref_ns3
        if gemmi.find_tabulated_residue(r.name).is_amino_acid() and r.seqid.num is not None
    ]
    ref_seq_a = gemmi.one_letter_code([r.name for r in ref_a_res])
    ref_seq_b = gemmi.one_letter_code([r.name for r in ref_b_res])
    ref_a_idx = {int(r.seqid.num): i for i, r in enumerate(ref_a_res) if r.seqid.num is not None}
    ref_b_idx = {int(r.seqid.num): i for i, r in enumerate(ref_b_res) if r.seqid.num is not None}
    ref_ca_a = {
        i: np.array([r["CA"][0].pos.x, r["CA"][0].pos.y, r["CA"][0].pos.z], dtype=np.float64)
        for i, r in enumerate(ref_a_res)
        if "CA" in r
    }
    ref_ca_b = {
        i: np.array([r["CA"][0].pos.x, r["CA"][0].pos.y, r["CA"][0].pos.z], dtype=np.float64)
        for i, r in enumerate(ref_b_res)
        if "CA" in r
    }

    ns3_list: list[tuple[dict[int, gemmi.Residue], dict[int, gemmi.Residue] | None]] = []
    ns2b_list: list[dict[int, gemmi.Residue]] = []
    for ch in st[0]:
        poly = [r for r in ch if gemmi.find_tabulated_residue(r.name).is_amino_acid()]
        if len(poly) < _MIN_NS2B_ALIGNED_RESIDUES:
            continue
        m_b, id_b = _align_poly_blosum62(ref_seq_b, poly)
        if id_b >= _MIN_NS3_SEQ_IDENTITY_PCT and len(m_b) >= _MIN_NS3_ALIGNED_RESIDUES:
            used_ids = {id(r) for r in m_b.values()}
            rem = [r for r in poly if id(r) not in used_ids]
            linked_a: dict[int, gemmi.Residue] | None = None
            if len(rem) >= _MIN_NS2B_ALIGNED_RESIDUES:
                m_a_rem, id_a_rem = _align_poly_blosum62(ref_seq_a, rem)
                if (
                    id_a_rem >= _MIN_NS2B_SEQ_IDENTITY_PCT
                    and len(m_a_rem) >= _MIN_NS2B_ALIGNED_RESIDUES
                ):
                    linked_a = m_a_rem
            ns3_list.append((m_b, linked_a))
        else:
            m_a_cand, id_a = _align_poly_blosum62(ref_seq_a, poly)
            if id_a >= _MIN_NS2B_SEQ_IDENTITY_PCT and len(m_a_cand) >= _MIN_NS2B_ALIGNED_RESIDUES:
                ns2b_list.append(m_a_cand)

    hairpin_indices = [ref_a_idx[n] for n in _NS2B_HAIRPIN_RESNUMS if n in ref_a_idx]
    idx_a82 = ref_a_idx.get(_NS2B_ANCHOR_RESNUM)
    idx_b75 = ref_b_idx.get(_NS3_ANCHOR_RESNUM)

    best_closed: tuple[float, gemmi.Transform] | None = None
    best_any: tuple[float, gemmi.Transform] | None = None
    for m_b, linked_a in ns3_list:
        if linked_a is not None:
            unit_m_a = linked_a
        else:
            pts_b = [
                np.array([r["CA"][0].pos.x, r["CA"][0].pos.y, r["CA"][0].pos.z], dtype=np.float64)
                for r in m_b.values()
                if "CA" in r
            ]
            c_b = np.mean(pts_b, axis=0) if pts_b else None
            best_m_a: dict[int, gemmi.Residue] = {}
            best_d = float("inf")
            for cand_m_a in ns2b_list:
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
                    best_m_a = cand_m_a
            unit_m_a = best_m_a

        src_pts: list[np.ndarray] = []
        ref_pts: list[np.ndarray] = []
        for idx, q_xyz in ref_ca_a.items():
            res = unit_m_a.get(idx)
            if res is not None and "CA" in res:
                p = res["CA"][0].pos
                src_pts.append(np.array([p.x, p.y, p.z], dtype=np.float64))
                ref_pts.append(q_xyz)
        for idx, q_xyz in ref_ca_b.items():
            res = m_b.get(idx)
            if res is not None and "CA" in res:
                p = res["CA"][0].pos
                src_pts.append(np.array([p.x, p.y, p.z], dtype=np.float64))
                ref_pts.append(q_xyz)
        if len(src_pts) < 3:
            continue
        tr, rmsd_a = _kabsch_trimmed_transform(
            np.array(src_pts, dtype=np.float64), np.array(ref_pts, dtype=np.float64)
        )
        if best_any is None or rmsd_a < best_any[0]:
            best_any = (rmsd_a, tr)

        has_hairpin = len(hairpin_indices) == len(_NS2B_HAIRPIN_RESNUMS) and all(
            idx in unit_m_a and "CA" in unit_m_a[idx] for idx in hairpin_indices
        )
        d_75_82: float | None = None
        if (
            idx_a82 is not None
            and idx_b75 is not None
            and idx_a82 in unit_m_a
            and idx_b75 in m_b
            and "CA" in unit_m_a[idx_a82]
            and "CA" in m_b[idx_b75]
        ):
            d_75_82 = float(m_b[idx_b75]["CA"][0].pos.dist(unit_m_a[idx_a82]["CA"][0].pos))
        is_closed_unit = (
            rmsd_a <= _MAX_CLOSED_CA_RMSD_A
            and has_hairpin
            and d_75_82 is not None
            and d_75_82 < _CLOSED_COFACTOR_MAX_ASP75_GLY82_CA_A
        )
        if is_closed_unit and (best_closed is None or rmsd_a < best_closed[0]):
            best_closed = (rmsd_a, tr)

    if best_closed is not None:
        conf_state = "closed_p4322" if is_p4322 else "closed_other_sg"
        return conf_state, round(best_closed[0], 3), best_closed[1]
    if best_any is not None:
        return "open_or_displaced", round(best_any[0], 3), best_any[1]
    return "open_or_displaced", None, None


def _safe_float(val: str | None) -> float | None:
    if val is None:
        return None
    s = gemmi.cif.as_string(val).strip()
    if not s or s in (".", "?"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _safe_int(val: str | None) -> int | None:
    f = _safe_float(val)
    return round(f) if f is not None else None


def _safe_str(val: str | None) -> str | None:
    if val is None:
        return None
    s = gemmi.cif.as_string(val).strip()
    if not s or s in (".", "?"):
        return None
    return s


def _parse_validation_cif(
    val_path: Path,
) -> tuple[dict[str, float | None], dict[tuple[str, str, str], dict[str, Any]]]:
    """Parse entry-level and per-instance density/geometry metrics from validation.cif."""
    summary: dict[str, float | None] = {
        "clashscore": None,
        "ramachandran_outliers_pct": None,
        "rotamer_outliers_pct": None,
        "rsrz_outliers_pct": None,
        "dcc_r": None,
        "dcc_rfree": None,
    }
    per_instance: dict[tuple[str, str, str], dict[str, Any]] = {}
    if not val_path.exists():
        return summary, per_instance

    doc = gemmi.cif.read(str(val_path))
    blk = doc.sole_block()
    summary["clashscore"] = _safe_float(blk.find_value("_pdbx_vrpt_summary_geometry.clashscore"))
    summary["ramachandran_outliers_pct"] = _safe_float(
        blk.find_value("_pdbx_vrpt_summary_geometry.percent_ramachandran_outliers")
    )
    summary["rotamer_outliers_pct"] = _safe_float(
        blk.find_value("_pdbx_vrpt_summary_geometry.percent_rotamer_outliers")
    )
    summary["rsrz_outliers_pct"] = _safe_float(
        blk.find_value("_pdbx_vrpt_summary_diffraction.percent_RSRZ_outliers")
    )
    summary["dcc_r"] = _safe_float(blk.find_value("_pdbx_vrpt_summary_diffraction.DCC_R"))
    summary["dcc_rfree"] = _safe_float(blk.find_value("_pdbx_vrpt_summary_diffraction.DCC_Rfree"))

    # Map instance_id -> (comp_id, auth_asym_id, auth_seq_id) + outlier counts
    id_to_key: dict[str, tuple[str, str, str]] = {}
    inst_loop = blk.find(
        "_pdbx_vrpt_model_instance.",
        [
            "id",
            "label_comp_id",
            "auth_asym_id",
            "auth_seq_id",
            "?count_clashes",
            "?count_mogul_bond_outliers",
            "?count_mogul_angle_outliers",
            "?count_mogul_torsion_outliers",
        ],
    )
    for row in inst_loop:
        inst_id = _safe_str(row[0])
        comp = _safe_str(row[1])
        ch = _safe_str(row[2])
        seq = _safe_str(row[3])
        if not (inst_id and comp and ch and seq):
            continue
        key = (comp.upper(), ch, seq)
        id_to_key[inst_id] = key
        per_instance[key] = {
            "rscc": None,
            "rsr": None,
            "rsrz": None,
            "ediam": None,
            "opia": None,
            "natoms_eds": None,
            "count_clashes": _safe_int(row[4]) if row.has(4) else 0,
            "count_mogul_bond_outliers": _safe_int(row[5]) if row.has(5) else 0,
            "count_mogul_angle_outliers": _safe_int(row[6]) if row.has(6) else 0,
            "count_mogul_torsion_outliers": _safe_int(row[7]) if row.has(7) else 0,
        }

    dens_loop = blk.find(
        "_pdbx_vrpt_model_instance_density.",
        [
            "instance_id",
            "?RSRCC",
            "?RSR",
            "?RSRZ",
            "?EDIAm",
            "?OPIA",
            "?natoms_eds",
        ],
    )
    for row in dens_loop:
        inst_id = _safe_str(row[0])
        if inst_id is None or inst_id not in id_to_key:
            continue
        key = id_to_key[inst_id]
        rec = per_instance[key]
        rec["rscc"] = _safe_float(row[1]) if row.has(1) else None
        rec["rsr"] = _safe_float(row[2]) if row.has(2) else None
        rec["rsrz"] = _safe_float(row[3]) if row.has(3) else None
        rec["ediam"] = _safe_float(row[4]) if row.has(4) else None
        rec["opia"] = _safe_float(row[5]) if row.has(5) else None
        rec["natoms_eds"] = _safe_int(row[6]) if row.has(6) else None

    return summary, per_instance


def assign_benchmark_tier(
    *,
    is_p4322: bool,
    conf_state: str,
    is_covalent: bool,
    site: str,
    min_sym_dist: float | None,
    resolution: float | None,
    rscc: float | None,
    ediam: float | None,
    mean_occ: float,
) -> str:
    """Assign a strict, fail-closed benchmark tier to a crystallographic ligand instance.

    ``Gold_P4322_Benchmark`` requires verified electron density metrics (``rscc is not None``
    and ``rscc >= 0.80``; ``ediam is not None`` and ``ediam >= 0.40``), resolution ``<= 2.5 A``,
    and mean occupancy ``>= 0.80``. Missing density metrics fail closed and cannot enter Gold.
    """
    if not is_p4322 or conf_state != "closed_p4322":
        return "Excluded_NonP4322_or_Open"
    if is_covalent:
        return "Excluded_Covalent"
    if site == "Surface/Crystal-Contact" or (min_sym_dist is not None and min_sym_dist < 3.2):
        return "Excluded_CrystalContact"
    if rscc is not None and rscc < 0.60:
        return "Excluded_LowDensity"
    if (
        resolution is not None
        and float(resolution) <= 2.5
        and rscc is not None
        and rscc >= 0.80
        and ediam is not None
        and ediam >= 0.40
        and mean_occ >= 0.80
    ):
        return "Gold_P4322_Benchmark"
    return "Silver_PanDDA_PartialOcc"


def _parse_mmcif_experimental_meta(cif_path: Path) -> dict[str, Any]:
    """Extract crystallization conditions, diffraction temperature, Matthews, and covalent links.

    Note on DMSO parsing: ``_exptl_crystal_grow.pdbx_details`` records the crystallization
    mother-liquor drop (typically 0.1 M sodium acetate pH 4.6-4.8, 0.2 M ammonium sulfate,
    PEG 2000), NOT the post-crystallization XChem/PanDDA ligand soaking buffer (typically
    10-20% v/v DMSO). We therefore distinguish ``has_dmso_in_crystallization_drop`` (drop
    text mention) from ``has_modeled_dmso`` (refined ``DMS`` cosolvent molecules in the
    mmCIF non-polymer entities) and report ``has_dmso`` as their union alongside
    ``dmso_source``.
    """
    doc = gemmi.cif.read(str(cif_path))
    blk = doc.sole_block()

    ph = _safe_float(blk.find_value("_exptl_crystal_grow.pH"))
    details = _safe_str(blk.find_value("_exptl_crystal_grow.pdbx_details")) or ""
    if ph is None and details:
        m = _PH_REGEX.search(details)
        if m:
            try:
                ph = float(m.group(1))
            except ValueError:
                ph = None

    grow_temp = _safe_float(blk.find_value("_exptl_crystal_grow.temp"))
    diff_temp = _safe_float(blk.find_value("_diffrn.ambient_temp"))
    grow_method = _safe_str(blk.find_value("_exptl_crystal_grow.method"))
    matthews = _safe_float(blk.find_value("_exptl_crystal.density_Matthews"))
    solv_pct = _safe_float(blk.find_value("_exptl_crystal.density_percent_sol"))

    det_lower = details.lower()
    has_dmso_in_drop = "dmso" in det_lower or "dimethyl sulfoxide" in det_lower

    # Detect modeled DMSO (CCD comp_id 'DMS') from soaking buffer in non-polymer entities
    nonpoly_comps = {
        (_safe_str(val) or "").upper() for val in blk.find_loop("_pdbx_entity_nonpoly.comp_id")
    }
    if not nonpoly_comps:
        single_np = _safe_str(blk.find_value("_pdbx_entity_nonpoly.comp_id"))
        if single_np:
            nonpoly_comps.add(single_np.upper())
    has_modeled_dmso = "DMS" in nonpoly_comps

    if has_dmso_in_drop and has_modeled_dmso:
        dmso_source = "drop_and_modeled"
    elif has_modeled_dmso:
        dmso_source = "modeled_soak_buffer"
    elif has_dmso_in_drop:
        dmso_source = "crystallization_drop"
    else:
        dmso_source = "none_recorded"

    # Extract covalent links involving non-polymer ligands
    covalent_keys: set[tuple[str, str, str]] = set()
    conn_loop = blk.find(
        "_struct_conn.",
        [
            "conn_type_id",
            "ptnr1_auth_asym_id",
            "ptnr1_auth_comp_id",
            "ptnr1_auth_seq_id",
            "ptnr2_auth_asym_id",
            "ptnr2_auth_comp_id",
            "ptnr2_auth_seq_id",
        ],
    )
    for row in conn_loop:
        ctype = (_safe_str(row[0]) or "").lower()
        if "covale" not in ctype:
            continue
        c1 = (_safe_str(row[2]) or "").upper()
        a1 = _safe_str(row[1]) or ""
        s1 = _safe_str(row[3]) or ""
        c2 = (_safe_str(row[5]) or "").upper()
        a2 = _safe_str(row[4]) or ""
        s2 = _safe_str(row[6]) or ""
        if c1 and not gemmi.find_tabulated_residue(c1).is_amino_acid():
            covalent_keys.add((c1, a1, s1))
        if c2 and not gemmi.find_tabulated_residue(c2).is_amino_acid():
            covalent_keys.add((c2, a2, s2))

    return {
        "crystallization_ph": ph,
        "crystallization_temp_k": grow_temp,
        "diffraction_temp_k": diff_temp,
        "crystallization_method": grow_method,
        "crystallization_details": details[:300] if details else None,
        "matthews_coeff": matthews,
        "solvent_content_pct": solv_pct,
        "has_peg": "peg" in det_lower,
        "has_ammonium_sulfate": ("ammonium sulfate" in det_lower or "(nh4)2so4" in det_lower),
        "has_acetate": "acetate" in det_lower,
        "has_dmso_in_crystallization_drop": has_dmso_in_drop,
        "has_modeled_dmso": has_modeled_dmso,
        "dmso_source": dmso_source,
        "has_dmso": has_dmso_in_drop or has_modeled_dmso,
        "covalent_keys": covalent_keys,
    }


def _load_density_maps(sf_path: Path) -> tuple[gemmi.FloatGrid | None, gemmi.FloatGrid | None]:
    """Build normalized 2Fo-Fc and Fo-Fc real-space maps from sf.cif.gz when FWT/DELFWT exist."""
    if not sf_path.exists():
        return None, None
    try:
        sf_doc = gemmi.cif.read(str(sf_path))
        rblocks = gemmi.as_refln_blocks(sf_doc)
        if not rblocks:
            return None, None
        rb = rblocks[0]
        h_loop = rb.block.find_loop("_refln.index_h")
        if not h_loop:
            return None, None
        tags = {t.split(".")[-1] for t in h_loop.get_loop().tags}
        map_2fofc: gemmi.FloatGrid | None = None
        map_fofc: gemmi.FloatGrid | None = None
        if "pdbx_FWT" in tags and "pdbx_PHWT" in tags:
            map_2fofc = rb.transform_f_phi_to_map("pdbx_FWT", "pdbx_PHWT", sample_rate=2.2)
            map_2fofc.normalize()
        if "pdbx_DELFWT" in tags and "pdbx_DELPHWT" in tags:
            map_fofc = rb.transform_f_phi_to_map("pdbx_DELFWT", "pdbx_DELPHWT", sample_rate=2.2)
            map_fofc.normalize()
        return map_2fofc, map_fofc
    except Exception:
        return None, None


def _classify_construct(title: str, poly_lengths: list[int], is_p4322: bool) -> str:
    t = title.lower()
    if "czipro" in t or (is_p4322 and len(poly_lengths) >= 2):
        return "cZiPro_unlinked"
    if "gzipro" in t or (len(poly_lengths) == 1 and poly_lengths[0] >= 200):
        return "gZiPro_linked"
    if "bzipro" in t:
        return "bZiPro_unlinked"
    if len(poly_lengths) >= 2:
        return "unlinked_other"
    return "linked_or_single_chain"


def _murcko_smiles(mol: Chem.Mol) -> str:
    fn: Any = MurckoScaffold.MurckoScaffoldSmiles
    return str(fn(mol=mol))


def run_experimental_benchmark(
    raw_dir: Path = Path("data/raw/openbind1_inputs"),
    ccd_dir: Path = Path("data/raw/zikv_ccd"),
    pubchem_dir: Path | None = None,
    processed_dir: Path = Path("data/processed"),
) -> dict[str, Any]:
    """Run comprehensive experimental methods, electron density, water, and solvent benchmark."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    files_dir = raw_dir / "files"

    entries_df = pl.read_parquet(raw_dir / "rcsb.entries.parquet")
    poly_df = pl.read_parquet(raw_dir / "rcsb.polymer_entities.parquet")
    citations_df = pl.read_parquet(raw_dir / "rcsb.citations.parquet")

    # Map pdb_id -> polymer lengths & primary citation
    poly_lengths_map: dict[str, list[int]] = defaultdict(list)
    for prow in poly_df.iter_rows(named=True):
        poly_lengths_map[str(prow["pdb_id"]).lower()].append(int(prow["length"]))

    primary_cit_map: dict[str, dict[str, Any]] = {}
    for crow in citations_df.iter_rows(named=True):
        if crow["is_primary"]:
            primary_cit_map[str(crow["pdb_id"]).lower()] = {
                "journal": crow["journal"],
                "year": crow["year"],
                "doi": crow["doi"],
                "title": crow["title"],
            }

    # Load CCD descriptors (comp_id -> smiles, inchi, inchikey)
    ccd_meta: dict[str, tuple[str, str, str]] = {}
    ccd_files_root = ccd_dir / "files" / "ccd"
    if ccd_files_root.exists():
        for cif_p in ccd_files_root.glob("*.cif"):
            ccd_meta[cif_p.stem.upper()] = _extract_ccd_descriptors(cif_p)

    # Load optional PubChem compounds if explicitly supplied (inchikey -> properties)
    pubchem_by_ik: dict[str, dict[str, Any]] = {}
    if pubchem_dir is not None:
        pubchem_parquet = pubchem_dir / "pubchem.compounds.parquet"
        if pubchem_parquet.exists():
            pc_df = pl.read_parquet(pubchem_parquet)
            for pcrow in pc_df.iter_rows(named=True):
                ik = str(pcrow.get("inchikey") or "").strip()
                if ik:
                    pubchem_by_ik[ik] = pcrow

    # Load apo 29HN reference
    st_ref = _load_structure(files_dir / "pdb_000029hn.cif.gz")
    ref_ns2b, ref_ns3 = _get_polymer_chains(st_ref[0])
    if ref_ns2b is None or ref_ns3 is None:
        msg = "Failed to locate NS2B and NS3 polymer chains in 29HN"
        raise RuntimeError(msg)

    pocket_pts = [
        r["CA"][0].pos for r in ref_ns3 if r.seqid.num in (51, 129, 135, 151, 161) and "CA" in r
    ]
    pocket_center = gemmi.Position(
        sum(p.x for p in pocket_pts) / len(pocket_pts),
        sum(p.y for p in pocket_pts) / len(pocket_pts),
        sum(p.z for p in pocket_pts) / len(pocket_pts),
    )
    as_pts = [
        r["CA"][0].pos for r in ref_ns3 if r.seqid.num in (69, 83, 116, 123, 164) and "CA" in r
    ]
    as_center = gemmi.Position(
        sum(p.x for p in as_pts) / len(as_pts),
        sum(p.y for p in as_pts) / len(as_pts),
        sum(p.z for p in as_pts) / len(as_pts),
    )

    # Pre-index reference protein heavy atoms for water H-bond partner detection
    ref_protein_atoms: list[tuple[str, gemmi.Position]] = []
    for tag, ch in (("NS2B", ref_ns2b), ("NS3", ref_ns3)):
        for r in ch:
            if not gemmi.find_tabulated_residue(r.name).is_amino_acid() or r.seqid.num is None:
                continue
            rlabel = f"{tag}:{r.name}{r.seqid.num}"
            for a in r:
                if a.element.name in ("N", "O", "S"):
                    ref_protein_atoms.append((rlabel, a.pos))

    methods_rows: list[dict[str, Any]] = []
    ligand_rows: list[dict[str, Any]] = []
    cosolvent_rows: list[dict[str, Any]] = []

    # High-resolution P4_322 water ensemble records
    water_obs: list[dict[str, Any]] = []
    p4322_highres_pdbs: set[str] = set()
    p4322_holo_lig_atoms_by_pdb: dict[str, list[gemmi.Position]] = defaultdict(list)

    for row in entries_df.iter_rows(named=True):
        wwpdb_id = str(row["pdb_id"]).lower()
        pid = wwpdb_id[-4:].upper() if wwpdb_id.startswith("pdb_0000") else wwpdb_id.upper()
        pub_date = str(row["_public_on"])
        title = str(row.get("title") or "")
        methods = row.get("experimental_methods") or []
        primary_method = str(methods[0]) if methods else "UNKNOWN"
        res = row.get("resolution_angstrom")
        r_work = row.get("r_work")
        r_free = row.get("r_free")
        r_gap = (
            round(float(r_free) - float(r_work), 4)
            if (r_free is not None and r_work is not None)
            else None
        )
        ref_sw = ", ".join(str(x) for x in (row.get("refinement_software") or []))

        cif_path = files_dir / f"{wwpdb_id}.cif.gz"
        sf_path = files_dir / f"{wwpdb_id}.sf.cif.gz"
        val_path = files_dir / f"{wwpdb_id}.validation.cif.gz"
        if not cif_path.exists():
            continue

        st_i = _load_structure(cif_path)
        sg = st_i.spacegroup_hm or str(row.get("space_group") or "")
        is_p4322 = "P 43 2 2" in sg

        conf_state, rmsd_to_29hn, sup_transform = evaluate_conformation_state(
            st_i,
            ref_ns2b,
            ref_ns3,
            primary_method=primary_method,
            is_p4322=is_p4322,
        )

        if pub_date < "2021-10-01":
            cutoff_era = "AF3 Window (<=2021-09-30)"
        elif pub_date < "2023-06-02":
            cutoff_era = "Boltz-2 Window (2021-10..2023-06)"
        else:
            cutoff_era = "Post-Boltz-2 (>2023-06-01)"

        exp_meta = _parse_mmcif_experimental_meta(cif_path)
        val_summary, val_instances = _parse_validation_cif(val_path)
        covalent_keys: set[tuple[str, str, str]] = exp_meta["covalent_keys"]

        is_pandda = (
            "pandda" in title.lower()
            or "xchem" in title.lower()
            or "fragment" in title.lower()
            or (is_p4322 and pub_date >= "2023-06-02")
        )
        construct_class = _classify_construct(title, poly_lengths_map.get(wwpdb_id, []), is_p4322)

        # Compute real-space 2Fo-Fc / Fo-Fc maps if FWT/DELFWT exist in sf.cif.gz
        map_2fofc, map_fofc = _load_density_maps(sf_path)

        cit = primary_cit_map.get(wwpdb_id, {})
        methods_rows.append(
            {
                "pdb_id": pid,
                "wwpdb_id": wwpdb_id,
                "public_on": pub_date,
                "cutoff_era": cutoff_era,
                "experimental_method": primary_method,
                "resolution_angstrom": float(res) if res is not None else None,
                "r_work": float(r_work) if r_work is not None else None,
                "r_free": float(r_free) if r_free is not None else None,
                "r_gap": r_gap,
                "dcc_r": val_summary["dcc_r"],
                "dcc_rfree": val_summary["dcc_rfree"],
                "clashscore": val_summary["clashscore"],
                "ramachandran_outliers_pct": val_summary["ramachandran_outliers_pct"],
                "rotamer_outliers_pct": val_summary["rotamer_outliers_pct"],
                "rsrz_outliers_pct": val_summary["rsrz_outliers_pct"],
                "space_group": sg,
                "is_p4322": is_p4322,
                "cell_a": round(st_i.cell.a, 2),
                "cell_b": round(st_i.cell.b, 2),
                "cell_c": round(st_i.cell.c, 2),
                "matthews_coeff": exp_meta["matthews_coeff"],
                "solvent_content_pct": exp_meta["solvent_content_pct"],
                "crystallization_ph": exp_meta["crystallization_ph"],
                "crystallization_temp_k": exp_meta["crystallization_temp_k"],
                "diffraction_temp_k": exp_meta["diffraction_temp_k"],
                "crystallization_method": exp_meta["crystallization_method"],
                "has_peg": exp_meta["has_peg"],
                "has_ammonium_sulfate": exp_meta["has_ammonium_sulfate"],
                "has_acetate": exp_meta["has_acetate"],
                "has_dmso_in_crystallization_drop": exp_meta["has_dmso_in_crystallization_drop"],
                "has_modeled_dmso": exp_meta["has_modeled_dmso"],
                "dmso_source": exp_meta["dmso_source"],
                "has_dmso": exp_meta["has_dmso"],
                "refinement_software": ref_sw,
                "is_pandda_xchem": is_pandda,
                "construct_class": construct_class,
                "conformation_state": conf_state,
                "ns3_ca_rmsd_to_29hn": rmsd_to_29hn,
                "water_count": row.get("water_count"),
                "has_sf_cif": sf_path.exists(),
                "has_fwt_map_coeffs": map_2fofc is not None,
                "primary_journal": cit.get("journal"),
                "primary_year": cit.get("year"),
                "primary_doi": cit.get("doi"),
            }
        )

        # NeighborSearch in native crystal frame for symmetry contacts & pocket B-factors
        ns_native: gemmi.NeighborSearch | None = None
        if st_i.cell.is_crystal():
            ns_native = gemmi.NeighborSearch(st_i[0], st_i.cell, 6.0).populate(include_h=False)

        # Collect protein heavy atoms in native frame for pocket B-factor calculation
        native_prot_atoms: list[tuple[gemmi.Position, float]] = [
            (a.pos, a.b_iso)
            for ch in st_i[0]
            for r in ch
            if gemmi.find_tabulated_residue(r.name).is_amino_acid()
            for a in r
            if a.element.name != "H"
        ]

        is_highres_p4322 = (
            conf_state == "closed_p4322"
            and sup_transform is not None
            and res is not None
            and float(res) <= 2.2
        )
        if is_highres_p4322:
            p4322_highres_pdbs.add(pid)

        # Scan ligands, cosolvents, and waters in native coords (transforming to 29HN)
        for ch in st_i[0]:
            for r in ch:
                rname = r.name.upper()
                if gemmi.find_tabulated_residue(rname).is_amino_acid():
                    continue
                seq_str = str(r.seqid.num) if r.seqid.num is not None else ""
                vrec = val_instances.get((rname, ch.name, seq_str), {})

                # 1) Waters in high-res P4_322 structures
                if rname == "HOH":
                    if not is_highres_p4322 or sup_transform is None:
                        continue
                    o_atoms = [a for a in r if a.element.name == "O"]
                    if not o_atoms:
                        continue
                    o_atom = o_atoms[0]
                    tpos = gemmi.Position(sup_transform.apply(o_atom.pos))
                    d_o = tpos.dist(pocket_center)
                    d_a = tpos.dist(as_center)
                    if min(d_o, d_a) > 12.0:
                        continue
                    w_2fofc = (
                        round(float(map_2fofc.interpolate_value(o_atom.pos)), 2)
                        if map_2fofc is not None
                        else None
                    )
                    water_obs.append(
                        {
                            "pdb_id": pid,
                            "x": tpos.x,
                            "y": tpos.y,
                            "z": tpos.z,
                            "b_factor": float(o_atom.b_iso),
                            "occupancy": float(o_atom.occ),
                            "rscc": vrec.get("rscc"),
                            "ediam": vrec.get("ediam"),
                            "map_2fofc_sigma": w_2fofc,
                        }
                    )
                    continue

                # 2) Cosolvents / buffers / ions in P4_322 structures
                if rname in COSOLVENT_CATEGORIES:
                    if conf_state != "closed_p4322" or sup_transform is None:
                        continue
                    hatoms = [a for a in r if a.element.name != "H"]
                    if not hatoms:
                        continue
                    tpts = [gemmi.Position(sup_transform.apply(a.pos)) for a in hatoms]
                    cx = sum(p.x for p in tpts) / len(tpts)
                    cy = sum(p.y for p in tpts) / len(tpts)
                    cz = sum(p.z for p in tpts) / len(tpts)
                    cpos = gemmi.Position(cx, cy, cz)
                    d_o = cpos.dist(pocket_center)
                    d_a = cpos.dist(as_center)
                    cosolvent_rows.append(
                        {
                            "pdb_id": pid,
                            "comp_id": rname,
                            "category": COSOLVENT_CATEGORIES[rname],
                            "auth_asym_id": ch.name,
                            "auth_seq_id": seq_str,
                            "x": round(cx, 2),
                            "y": round(cy, 2),
                            "z": round(cz, 2),
                            "dist_orthosteric_angstrom": round(d_o, 2),
                            "dist_allosteric_angstrom": round(d_a, 2),
                            "in_orthosteric_cleft": d_o <= 10.0,
                            "in_allosteric_pocket": d_a <= 10.0,
                            "mean_occupancy": round(float(np.mean([a.occ for a in hatoms])), 3),
                            "mean_b_factor": round(float(np.mean([a.b_iso for a in hatoms])), 2),
                            "rscc": vrec.get("rscc"),
                            "ediam": vrec.get("ediam"),
                        }
                    )
                    continue

                # 3) Non-solvent small-molecule ligands (>= 6 heavy atoms)
                if rname in EXCLUDE_SOLVENTS_IONS:
                    continue
                hatoms = [a for a in r if a.element.name != "H"]
                if len(hatoms) < 6:
                    continue

                mean_occ = round(float(np.mean([a.occ for a in hatoms])), 3)
                min_occ = round(float(np.min([a.occ for a in hatoms])), 3)
                mean_b = round(float(np.mean([a.b_iso for a in hatoms])), 2)

                # Pocket mean B-factor within 5.0 A in native frame
                pocket_bs = [
                    pb
                    for ppos, pb in native_prot_atoms
                    if any(a.pos.dist(ppos) <= 5.0 for a in hatoms)
                ]
                pocket_b = round(float(np.mean(pocket_bs)), 2) if pocket_bs else None
                b_ratio = round(mean_b / pocket_b, 3) if (pocket_b and pocket_b > 0) else None

                # Minimum distance to symmetry-mate PROTEIN heavy atom (excluding same ASU)
                min_sym_dist: float | None = None
                if ns_native is not None:
                    best_d = 99.0
                    for a in hatoms:
                        for mark in ns_native.find_atoms(a.pos, "\0", radius=6.0):
                            m_res = st_i[0][mark.chain_idx][mark.residue_idx]
                            if not gemmi.find_tabulated_residue(m_res.name).is_amino_acid():
                                continue
                            orig_pos = m_res[mark.atom_idx].pos
                            nim = st_i.cell.find_nearest_pbc_image(a.pos, orig_pos, mark.image_idx)
                            if mark.image_idx == 0 and nim.same_asu():
                                continue
                            d = nim.dist()
                            if d < best_d:
                                best_d = d
                    if best_d < 99.0:
                        min_sym_dist = round(best_d, 2)

                # Direct 2Fo-Fc and Fo-Fc density sampling at ligand heavy atoms
                map_2f_mean: float | None = None
                map_2f_min: float | None = None
                map_fofc_max: float | None = None
                if map_2fofc is not None:
                    vals_2f = [float(map_2fofc.interpolate_value(a.pos)) for a in hatoms]
                    map_2f_mean = round(float(np.mean(vals_2f)), 2)
                    map_2f_min = round(float(np.min(vals_2f)), 2)
                if map_fofc is not None:
                    vals_df = [abs(float(map_fofc.interpolate_value(a.pos))) for a in hatoms]
                    map_fofc_max = round(float(np.max(vals_df)), 2)

                # Site assignment in 29HN frame
                d_ortho: float | None = None
                d_allo: float | None = None
                site = "Other/Non-P4322"
                if (
                    sup_transform is not None
                    and rmsd_to_29hn is not None
                    and rmsd_to_29hn <= _MAX_CLOSED_CA_RMSD_A
                ):
                    tpts = [gemmi.Position(sup_transform.apply(a.pos)) for a in hatoms]
                    cx = sum(p.x for p in tpts) / len(tpts)
                    cy = sum(p.y for p in tpts) / len(tpts)
                    cz = sum(p.z for p in tpts) / len(tpts)
                    cpos = gemmi.Position(cx, cy, cz)
                    d_ortho = round(cpos.dist(pocket_center), 2)
                    d_allo = round(cpos.dist(as_center), 2)
                    if is_p4322 and min(d_ortho, d_allo) <= 16.0:
                        site = (
                            "Box 1: Orthosteric (S1-S2)"
                            if d_ortho <= d_allo
                            else "Box 2: Allosteric (AS1'/AS2')"
                        )
                        if is_highres_p4322:
                            p4322_holo_lig_atoms_by_pdb[pid].extend(tpts)
                    elif is_p4322:
                        site = "Surface/Crystal-Contact"

                is_cov = (rname, ch.name, seq_str) in covalent_keys
                smi, _, ik = ccd_meta.get(rname, ("", "", ""))
                pc = pubchem_by_ik.get(ik, {}) if ik else {}
                mol = Chem.MolFromSmiles(smi) if smi else None
                scaf = _murcko_smiles(mol) if mol is not None else None
                n_stereo = _count_defined_chiral_centers(mol) if mol is not None else None

                rscc_val = vrec.get("rscc")
                ediam_val = vrec.get("ediam")

                # Assign rigorous, fail-closed benchmark tier
                btier = assign_benchmark_tier(
                    is_p4322=is_p4322,
                    conf_state=conf_state,
                    is_covalent=is_cov,
                    site=site,
                    min_sym_dist=min_sym_dist,
                    resolution=float(res) if res is not None else None,
                    rscc=rscc_val,
                    ediam=ediam_val,
                    mean_occ=mean_occ,
                )

                ligand_rows.append(
                    {
                        "pdb_id": pid,
                        "comp_id": rname,
                        "auth_asym_id": ch.name,
                        "auth_seq_id": seq_str,
                        "heavy_atoms": len(hatoms),
                        "is_p4322": is_p4322,
                        "experimental_method": primary_method,
                        "resolution_angstrom": float(res) if res is not None else None,
                        "is_covalent": is_cov,
                        "site": site,
                        "dist_orthosteric_angstrom": d_ortho,
                        "dist_allosteric_angstrom": d_allo,
                        "mean_occupancy": mean_occ,
                        "min_occupancy": min_occ,
                        "mean_b_factor": mean_b,
                        "pocket_mean_b_factor": pocket_b,
                        "b_factor_ratio": b_ratio,
                        "min_sym_contact_dist_angstrom": min_sym_dist,
                        "rscc": rscc_val,
                        "rsr": vrec.get("rsr"),
                        "rsrz": vrec.get("rsrz"),
                        "ediam": ediam_val,
                        "opia": vrec.get("opia"),
                        "natoms_eds": vrec.get("natoms_eds"),
                        "count_clashes": vrec.get("count_clashes"),
                        "count_mogul_bond_outliers": vrec.get("count_mogul_bond_outliers"),
                        "count_mogul_angle_outliers": vrec.get("count_mogul_angle_outliers"),
                        "count_mogul_torsion_outliers": vrec.get("count_mogul_torsion_outliers"),
                        "map_2fofc_mean_sigma": map_2f_mean,
                        "map_2fofc_min_sigma": map_2f_min,
                        "map_fofc_max_abs_sigma": map_fofc_max,
                        "smiles": smi or None,
                        "inchikey": ik or None,
                        "pubchem_cid": pc.get("cid"),
                        "xlogp": pc.get("xlogp"),
                        "tpsa": pc.get("tpsa"),
                        "complexity": pc.get("complexity"),
                        "pubchem_charge": pc.get("charge"),
                        "hbd": pc.get("h_bond_donor_count"),
                        "hba": pc.get("h_bond_acceptor_count"),
                        "rotatable_bonds": pc.get("rotatable_bond_count"),
                        "defined_stereo_centers": n_stereo,
                        "murcko_scaffold": scaf,
                        "benchmark_tier": btier,
                    }
                )

    # Cluster high-resolution P4_322 crystallographic waters into conserved sites (greedy 1.1 A)
    n_highres = len(p4322_highres_pdbs)
    clusters: list[dict[str, Any]] = []
    # Sort by B-factor ascending so best-ordered waters seed clusters first
    water_obs.sort(key=lambda w: w["b_factor"])
    for w in water_obs:
        wpos = gemmi.Position(w["x"], w["y"], w["z"])
        best_c: dict[str, Any] | None = None
        best_d = 1.15
        for c in clusters:
            if w["pdb_id"] in c["pdbs"]:
                continue
            d = wpos.dist(c["center"])
            if d < best_d:
                best_d = d
                best_c = c
        if best_c is not None:
            best_c["items"].append(w)
            best_c["pdbs"].add(w["pdb_id"])
            xs = [it["x"] for it in best_c["items"]]
            ys = [it["y"] for it in best_c["items"]]
            zs = [it["z"] for it in best_c["items"]]
            best_c["center"] = gemmi.Position(
                float(np.mean(xs)), float(np.mean(ys)), float(np.mean(zs))
            )
        else:
            clusters.append(
                {
                    "center": wpos,
                    "items": [w],
                    "pdbs": {w["pdb_id"]},
                }
            )

    # Keep clusters present in >= 20% of high-res P4_322 structures
    clusters.sort(key=lambda c: len(c["pdbs"]), reverse=True)
    water_network_rows: list[dict[str, Any]] = []
    n_holo_highres = len(p4322_holo_lig_atoms_by_pdb)
    w_rank = 0
    for c in clusters:
        n_pres = len(c["pdbs"])
        cons_pct = n_pres / max(n_highres, 1) * 100.0
        if cons_pct < 20.0:
            continue
        w_rank += 1
        w_center: gemmi.Position = c["center"]
        d_o = w_center.dist(pocket_center)
        d_a = w_center.dist(as_center)
        if d_o <= 8.5:
            region = "Orthosteric (S1-S2)"
        elif d_a <= 8.5:
            region = "Allosteric (AS1'/AS2')"
        else:
            region = "Active-Site Shell"

        # H-bond protein partners within 3.5 A in 29HN
        partners = sorted(
            {rlabel for rlabel, ppos in ref_protein_atoms if w_center.dist(ppos) <= 3.5}
        )

        # Bridging vs displacement across high-res P4_322 holo structures
        n_bridging = 0
        n_displaced = 0
        for h_pid, lig_pts in p4322_holo_lig_atoms_by_pdb.items():
            min_ld = min(w_center.dist(lp) for lp in lig_pts)
            if h_pid in c["pdbs"] and 2.2 <= min_ld <= 3.8:
                n_bridging += 1
            elif h_pid not in c["pdbs"] and min_ld <= 2.2:
                n_displaced += 1

        bridging_pct = round(n_bridging / max(n_holo_highres, 1) * 100.0, 1)
        disp_pct = round(n_displaced / max(n_holo_highres, 1) * 100.0, 1)
        if n_bridging >= 5 and n_bridging >= n_displaced:
            role = "Bridging (Ligand-Mediated)"
        elif n_displaced >= 5:
            role = "Displaceable Pocket Water"
        else:
            role = "Conserved Structural"

        items = c["items"]
        bfacs = [it["b_factor"] for it in items]
        rsccs = [it["rscc"] for it in items if it["rscc"] is not None]
        ediams = [it["ediam"] for it in items if it["ediam"] is not None]
        sigmas = [it["map_2fofc_sigma"] for it in items if it["map_2fofc_sigma"] is not None]

        water_network_rows.append(
            {
                "water_cluster_id": f"W{w_rank:02d}",
                "x": round(w_center.x, 2),
                "y": round(w_center.y, 2),
                "z": round(w_center.z, 2),
                "pocket_region": region,
                "dist_orthosteric_angstrom": round(d_o, 2),
                "dist_allosteric_angstrom": round(d_a, 2),
                "n_structures_present": n_pres,
                "n_structures_total": n_highres,
                "conservation_pct": round(cons_pct, 1),
                "present_in_29hn": "29HN" in c["pdbs"],
                "present_in_8pn6": "8PN6" in c["pdbs"],
                "mean_b_factor": round(float(np.mean(bfacs)), 2),
                "median_b_factor": round(float(np.median(bfacs)), 2),
                "mean_rscc": round(float(np.mean(rsccs)), 3) if rsccs else None,
                "mean_ediam": round(float(np.mean(ediams)), 3) if ediams else None,
                "mean_2fofc_sigma": round(float(np.mean(sigmas)), 2) if sigmas else None,
                "hbond_partners": ", ".join(partners[:6]),
                "n_holo_bridging": n_bridging,
                "n_holo_displaced": n_displaced,
                "bridging_pct": bridging_pct,
                "displacement_pct": disp_pct,
                "functional_role": role,
            }
        )

    pl.DataFrame(methods_rows).write_parquet(processed_dir / "experimental_methods_audit.parquet")
    pl.DataFrame(ligand_rows).write_parquet(processed_dir / "ligand_density_quality.parquet")
    pl.DataFrame(water_network_rows).write_parquet(
        processed_dir / "conserved_water_network.parquet"
    )
    pl.DataFrame(cosolvent_rows).write_parquet(
        processed_dir / "solvent_cosolvent_inventory.parquet"
    )

    return {
        "entries_audited": len(methods_rows),
        "ligand_instances_audited": len(ligand_rows),
        "benchmark_tiers": dict(Counter(r["benchmark_tier"] for r in ligand_rows)),
        "highres_p4322_structures": n_highres,
        "conserved_water_clusters": len(water_network_rows),
        "water_roles": dict(Counter(r["functional_role"] for r in water_network_rows)),
        "cosolvent_instances": len(cosolvent_rows),
        "cosolvent_top5": dict(Counter(r["comp_id"] for r in cosolvent_rows).most_common(5)),
        "pubchem_joined_ligands": sum(1 for r in ligand_rows if r["pubchem_cid"] is not None),
    }
