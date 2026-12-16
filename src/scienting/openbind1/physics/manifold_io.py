# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""29HN Kabsch alignment, CCD ligand 3D reconstruction, and X-ray quality weights."""

from __future__ import annotations

import math
from pathlib import Path

import gemmi
import numpy as np
from numpy.typing import NDArray
from rdkit import Chem

from scienting.openbind1.physics.types import (
    CANONICAL_CHAIN_A_BOUNDS,
    CANONICAL_CHAIN_B_BOUNDS,
    Track1PhysicsError,
)
from scienting.openbind1.scoring import _is_aa, _std_aa_name

MAX_CLOSED_NS3_CA_RMSD_A: float = 0.85
MAX_CLOSED_NS2B_CA_RMSD_A: float = 1.20
MIN_LIGAND_HA: int = 6
MAX_LIGAND_HA: int = 65


def compute_xray_quality_weight(
    *,
    rscc: float,
    resolution_angstrom: float,
    benchmark_tier: str,
    heavy_atoms: int,
) -> float:
    """Compute continuous experimental X-ray quality weight ``w_xray in [0, 1]``."""
    x = max(-60.0, min(60.0, (rscc - 0.75) / 0.04))
    w_rscc = 1.0 / (1.0 + math.exp(-x))
    excess_res = max(0.0, resolution_angstrom - 1.75)
    w_res = max(0.20, math.exp(-(excess_res * excess_res) / 1.44))
    tier_occ = {
        "Gold_P4322_Benchmark": 1.00,
        "Closed_Holo_HighRSCC": 0.94,
        "Silver_PanDDA_PartialOcc": 0.82,
    }.get(benchmark_tier, 0.75)
    excess_ha = max(0.0, float(heavy_atoms) - 36.0)
    w_ha = math.exp(-(excess_ha * excess_ha) / 25.0)
    return round(max(0.0, min(1.0, w_rscc * w_res * tier_occ * w_ha)), 6)


def kabsch_transform(
    p_src: NDArray[np.float64],
    q_ref: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], float]:
    """Compute proper rigid rotation ``(R, t, rmsd)`` minimizing ``||p_src @ R.T + t - q_ref||``."""
    cp = np.mean(p_src, axis=0)
    cq = np.mean(q_ref, axis=0)
    u_mat, _, vt_mat = np.linalg.svd((p_src - cp).T @ (q_ref - cq))
    rot = vt_mat.T @ u_mat.T
    if np.linalg.det(rot) < 0.0:
        vt_mat[-1, :] *= -1.0
        rot = vt_mat.T @ u_mat.T
    trans = cq - rot @ cp
    rmsd = float(np.sqrt(np.mean(np.sum(((p_src @ rot.T + trans) - q_ref) ** 2, axis=1))))
    return rot, trans, rmsd


def load_ref_29hn_ca_maps(
    ref_29hn_cif: Path,
) -> tuple[
    dict[int, NDArray[np.float64]],
    dict[int, NDArray[np.float64]],
    list[int],
    list[int],
    str,
    str,
]:
    """Extract canonical Chain A/B CA maps, exact residue numbers, and 1-letter sequences."""
    st = gemmi.read_structure(str(ref_29hn_cif))
    st.setup_entities()
    st.remove_alternative_conformations()
    ref_a: dict[int, NDArray[np.float64]] = {}
    ref_b: dict[int, NDArray[np.float64]] = {}
    rnums_a: list[int] = []
    rnums_b: list[int] = []
    seq_a_res: list[str] = []
    seq_b_res: list[str] = []
    for ch_id, bounds, target_map, rnum_out, seq_out in (
        ("A", CANONICAL_CHAIN_A_BOUNDS, ref_a, rnums_a, seq_a_res),
        ("B", CANONICAL_CHAIN_B_BOUNDS, ref_b, rnums_b, seq_b_res),
    ):
        ch = st[0].find_chain(ch_id)
        if ch is None:
            msg = f"Reference 29HN chain {ch_id} missing in {ref_29hn_cif}"
            raise Track1PhysicsError(msg)
        for res in ch:
            if not _is_aa(res) or res.seqid.num is None:
                continue
            rnum = int(res.seqid.num)
            if bounds[0] <= rnum <= bounds[1] and "CA" in res:
                p = res["CA"][0].pos
                target_map[rnum] = np.array([p.x, p.y, p.z], dtype=np.float64)
                rnum_out.append(rnum)
                seq_out.append(_std_aa_name(res.name))
    return (
        ref_a,
        ref_b,
        rnums_a,
        rnums_b,
        gemmi.one_letter_code(seq_a_res),
        gemmi.one_letter_code(seq_b_res),
    )


def _align_polymer_to_ref_seq(
    ref_seq: str,
    ref_rnums: list[int],
    poly_res: list[gemmi.Residue],
    bounds: tuple[int, int],
) -> dict[int, gemmi.Residue]:
    tgt_seq = gemmi.one_letter_code([_std_aa_name(r.name) for r in poly_res])
    al = gemmi.align_string_sequences(list(ref_seq), list(tgt_seq), [], gemmi.AlignmentScoring("b"))
    mapping: dict[int, gemmi.Residue] = {}
    idx_by_rnum: dict[int, int] = {}
    i_ref = 0
    i_tgt = 0
    num_buf = ""
    for ch in al.cigar_str():
        if ch.isdigit():
            num_buf += ch
            continue
        n = int(num_buf)
        num_buf = ""
        if ch == "M":
            for _ in range(n):
                if n >= 3 and i_ref < len(ref_rnums) and i_tgt < len(poly_res):
                    rnum = ref_rnums[i_ref]
                    mapping[rnum] = poly_res[i_tgt]
                    idx_by_rnum[rnum] = i_tgt
                i_ref += 1
                i_tgt += 1
        elif ch == "I":
            i_ref += n
        elif ch == "D":
            i_tgt += n

    if idx_by_rnum:
        min_rn = min(idx_by_rnum)
        cur_idx = idx_by_rnum[min_rn]
        while min_rn > bounds[0] and cur_idx > 0:
            min_rn -= 1
            cur_idx -= 1
            mapping[min_rn] = poly_res[cur_idx]
        max_rn = max(idx_by_rnum)
        cur_idx = idx_by_rnum[max_rn]
        while max_rn < bounds[1] and cur_idx + 1 < len(poly_res):
            max_rn += 1
            cur_idx += 1
            mapping[max_rn] = poly_res[cur_idx]
    return mapping


def find_dimer_alignment_to_29hn(
    st: gemmi.Structure,
    ref_a: dict[int, NDArray[np.float64]],
    ref_b: dict[int, NDArray[np.float64]],
    rnums_a: list[int],
    rnums_b: list[int],
    seq_a: str,
    seq_b: str,
) -> (
    tuple[
        dict[int, gemmi.Residue],
        dict[int, gemmi.Residue],
        NDArray[np.float64],
        NDArray[np.float64],
        float,
        float,
    ]
    | None
):
    """Align NS2B-NS3 dimer onto canonical 29HN frame and enforce closed-conformation CA gates."""
    best_ns3: tuple[dict[int, gemmi.Residue], float] | None = None
    ns2b_cands: list[dict[int, gemmi.Residue]] = []
    seq_b_by_rnum = dict(zip(rnums_b, seq_b, strict=True))

    for ch in st[0]:
        poly = [r for r in ch if _is_aa(r)]
        if len(poly) < 15:
            continue
        mb = _align_polymer_to_ref_seq(seq_b, rnums_b, poly, CANONICAL_CHAIN_B_BOUNDS)
        if len(mb) >= 100:
            ident = sum(
                1
                for rn, r in mb.items()
                if rn in seq_b_by_rnum
                and gemmi.one_letter_code([_std_aa_name(r.name)]) == seq_b_by_rnum[rn]
            ) / float(len(seq_b))
            if ident >= 0.45 and (best_ns3 is None or len(mb) > len(best_ns3[0])):
                best_ns3 = (mb, ident)
        else:
            ma = _align_polymer_to_ref_seq(seq_a, rnums_a, poly, CANONICAL_CHAIN_A_BOUNDS)
            if len(ma) >= 20:
                ns2b_cands.append(ma)

    if best_ns3 is None:
        return None
    map_b = best_ns3[0]
    p_b: list[NDArray[np.float64]] = []
    q_b: list[NDArray[np.float64]] = []
    for rn, q_pt in ref_b.items():
        if rn in map_b and "CA" in map_b[rn]:
            pos = map_b[rn]["CA"][0].pos
            p_b.append(np.array([pos.x, pos.y, pos.z], dtype=np.float64))
            q_b.append(q_pt)
    if len(p_b) < 80:
        return None
    rot, trans, ns3_rmsd = kabsch_transform(np.asarray(p_b), np.asarray(q_b))
    if ns3_rmsd > MAX_CLOSED_NS3_CA_RMSD_A:
        return None

    best_map_a: dict[int, gemmi.Residue] = {}
    best_ns2b_rmsd = float("inf")
    for ma in ns2b_cands:
        errs: list[float] = []
        for rn, q_pt in ref_a.items():
            if rn in ma and "CA" in ma[rn]:
                pos = ma[rn]["CA"][0].pos
                pt = np.array([pos.x, pos.y, pos.z], dtype=np.float64) @ rot.T + trans
                errs.append(float(np.sum((pt - q_pt) ** 2)))
        if len(errs) >= 20:
            rmsd_a = math.sqrt(float(np.mean(errs)))
            if rmsd_a < best_ns2b_rmsd:
                best_ns2b_rmsd = rmsd_a
                best_map_a = ma
    if best_ns2b_rmsd > MAX_CLOSED_NS2B_CA_RMSD_A:
        return None
    return best_map_a, map_b, rot, trans, ns3_rmsd, best_ns2b_rmsd


def write_canonical_29hn_receptor(
    pdb_id: str,
    map_a: dict[int, gemmi.Residue],
    map_b: dict[int, gemmi.Residue],
    rot: NDArray[np.float64],
    trans: NDArray[np.float64],
    out_pdb: Path,
) -> gemmi.Structure:
    """Write canonical 195-residue heavy-atom receptor PDB in the 29HN coordinate frame."""
    out_st = gemmi.Structure()
    out_st.name = pdb_id
    model = gemmi.Model(1)
    for ch_id, bounds, rmap in (
        ("A", CANONICAL_CHAIN_A_BOUNDS, map_a),
        ("B", CANONICAL_CHAIN_B_BOUNDS, map_b),
    ):
        ch = gemmi.Chain(ch_id)
        for rnum in range(bounds[0], bounds[1] + 1):
            src_r = rmap.get(rnum)
            if src_r is None:
                continue
            nr = gemmi.Residue()
            nr.name = _std_aa_name(src_r.name)
            nr.seqid = gemmi.SeqId(rnum, " ")
            nr.entity_type = gemmi.EntityType.Polymer
            seen: set[str] = set()
            for atom in src_r.first_conformer():
                an = atom.name.strip()
                if atom.is_hydrogen() or an == "OXT" or an in seen:
                    continue
                seen.add(an)
                xyz = (
                    np.array([atom.pos.x, atom.pos.y, atom.pos.z], dtype=np.float64) @ rot.T + trans
                )
                na = atom.clone()
                na.name = an
                na.altloc = "\x00"
                na.occ = 1.0
                na.pos = gemmi.Position(float(xyz[0]), float(xyz[1]), float(xyz[2]))
                nr.add_atom(na)
            ch.add_residue(nr)
        model.add_chain(ch)
    out_st.add_model(model)
    out_st.add_entity_types()
    clean_lines = [
        ln
        for ln in out_st.make_pdb_string().splitlines()
        if ln.startswith(("ATOM  ", "TER", "END"))
    ]
    out_pdb.parent.mkdir(parents=True, exist_ok=True)
    out_pdb.write_text("\n".join(clean_lines) + "\n", encoding="utf-8")
    return out_st


def reconstruct_ccd_ligand_3d(
    ccd_cif: Path,
    res: gemmi.Residue,
    rot: NDArray[np.float64],
    trans: NDArray[np.float64],
) -> tuple[Chem.Mol, str] | None:
    """Reconstruct sanitized 3D RDKit ligand from CCD bond orders and aligned coordinates."""
    doc = gemmi.cif.read_file(str(ccd_cif))
    block = doc.sole_block()
    atom_ids = [
        gemmi.cif.as_string(v).strip() for v in block.find_values("_chem_comp_atom.atom_id")
    ]
    syms = [
        gemmi.cif.as_string(v).strip().upper()
        for v in block.find_values("_chem_comp_atom.type_symbol")
    ]
    chgs = [gemmi.cif.as_string(v).strip() for v in block.find_values("_chem_comp_atom.charge")]
    ccd_atoms: dict[str, tuple[str, int]] = {}
    for i, aid in enumerate(atom_ids):
        sym = syms[i] if i < len(syms) else "C"
        if sym in ("H", "D"):
            continue
        sym_norm = sym[0] + sym[1:].lower() if len(sym) > 1 else sym
        chg = round(float(chgs[i])) if (i < len(chgs) and chgs[i] not in ("?", ".", "")) else 0
        ccd_atoms[aid] = (sym_norm, chg)

    coords: dict[str, NDArray[np.float64]] = {}
    for atom in res.first_conformer():
        if atom.is_hydrogen():
            continue
        an = atom.name.strip()
        if an not in coords:
            coords[an] = (
                np.array([atom.pos.x, atom.pos.y, atom.pos.z], dtype=np.float64) @ rot.T + trans
            )

    rw = Chem.RWMol()
    name_to_idx: dict[str, int] = {}
    for an in coords:
        if an not in ccd_atoms:
            continue
        sym_norm, chg = ccd_atoms[an]
        atom_rd = Chem.Atom(sym_norm)
        atom_rd.SetFormalCharge(chg)
        name_to_idx[an] = rw.AddAtom(atom_rd)

    if len(name_to_idx) < MIN_LIGAND_HA or len(name_to_idx) > MAX_LIGAND_HA:
        return None

    b1 = [gemmi.cif.as_string(v).strip() for v in block.find_values("_chem_comp_bond.atom_id_1")]
    b2 = [gemmi.cif.as_string(v).strip() for v in block.find_values("_chem_comp_bond.atom_id_2")]
    bo = [
        gemmi.cif.as_string(v).strip().upper()
        for v in block.find_values("_chem_comp_bond.value_order")
    ]
    bond_map = {
        "SING": Chem.BondType.SINGLE,
        "DOUB": Chem.BondType.DOUBLE,
        "TRIP": Chem.BondType.TRIPLE,
        "AROM": Chem.BondType.AROMATIC,
        "DELO": Chem.BondType.AROMATIC,
    }
    for i in range(min(len(b1), len(b2))):
        if b1[i] in name_to_idx and b2[i] in name_to_idx:
            i1, i2 = name_to_idx[b1[i]], name_to_idx[b2[i]]
            if rw.GetBondBetweenAtoms(i1, i2) is None:
                bt = bond_map.get(bo[i] if i < len(bo) else "SING", Chem.BondType.SINGLE)
                rw.AddBond(i1, i2, bt)

    mol = rw.GetMol()
    conf = Chem.Conformer(mol.GetNumAtoms())
    for an, idx in name_to_idx.items():
        x, y, z = coords[an]
        conf.SetAtomPosition(idx, (float(x), float(y), float(z)))
    mol.AddConformer(conf, assignId=True)
    if Chem.SanitizeMol(mol, catchErrors=True) != Chem.SanitizeFlags.SANITIZE_NONE:
        return None
    Chem.AssignStereochemistryFrom3D(mol)
    smi = str(Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True))
    return mol, smi
