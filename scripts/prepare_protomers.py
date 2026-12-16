#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Local S3 (PLAN v3.1): Track-B pH 4.8 Protonated Receptors, 175 Protomer Pairs,
and Blind-400 Asymmetric Neutral Ring-NH Tautomer Enumeration.

Owned outputs:
  - data/holo_library/receptors_prot_ph48/<PDB>.pdb (154 files)
  - data/triage/protomer_pairs_175.json
  - data/triage/ring_nh_tautomers_blind400.json

Never modifies contents of data/holo_library/receptors_154/*.pdb
(enforces read-only chmod 0444 only).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import multiprocessing
import os
import stat
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import gemmi
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]
REC154_DIR = ROOT / "data" / "holo_library" / "receptors_154"
PROT_DIR = ROOT / "data" / "holo_library" / "receptors_prot_ph48"
M4_CSV = ROOT / "data" / "triage" / "ligand_prep_telemetry.csv"
PROTOMER_JSON = ROOT / "data" / "triage" / "protomer_pairs_175.json"
TAUTOMER_JSON = ROOT / "data" / "triage" / "ring_nh_tautomers_blind400.json"

EXCLUDED_APROTIC_TETRAZOLES = frozenset({"blind_challenge_228", "blind_challenge_253"})
HISTAMINE_DISTAL_BASE_LEADS = frozenset({"blind_challenge_021", "blind_challenge_024"})
HIS51_VARIANT_MAP: dict[str, tuple[str, float]] = {
    "hid": ("HID", 0.0),
    "hip": ("HIP", 1.0),
}


def resolve_his51_variant(his51_state: str) -> tuple[str, float]:
    """Return ``(amber_variant, expected_q_his51)`` for ``'hid'`` or ``'hip'``."""
    key = his51_state.strip().lower()
    if key not in HIS51_VARIANT_MAP:
        allowed = tuple(HIS51_VARIANT_MAP)
        raise ValueError(f"Unsupported --his51-state {his51_state!r}; expected one of {allowed}.")
    return HIS51_VARIANT_MAP[key]


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for S3 pH 4.8 receptor protonation & protomer prep."""
    parser = argparse.ArgumentParser(
        description=(
            "Build pH 4.8 Track-B protonated receptors, 175 protomer pairs, "
            "and Blind-400 neutral ring-NH tautomers."
        )
    )
    parser.add_argument(
        "--his51-state",
        choices=("hid", "hip"),
        default="hid",
        help=(
            "Protonation state for catalytic B:HIS51 (default: 'hid' preserves frozen Track-2 "
            "replay; 'hip' assigns +1 HIP inside OpenMM)."
        ),
    )
    return parser


# SMARTS for protomer pair toggling
_PAT_COOH = Chem.MolFromSmarts("[CX3](=O)[OX2H1]")
_PAT_NH_PLUS_AROM = Chem.MolFromSmarts("[nH+;r5,r6]")
_BASE_SITES: list[tuple[str, Chem.Mol, bool]] = [
    ("benzimidazole", Chem.MolFromSmarts("[nX2;+0]1:[c]:[nX3]:c2ccccc12"), True),
    ("imidazole", Chem.MolFromSmarts("[nX2;+0]1:[c]:[nX3]:[c]:[c]:1"), True),
    (
        "aminopyridine",
        Chem.MolFromSmarts("[nX2;r6;+0]1:[c]([NX3;H2,H1;+0]):[c]:[c]:[c]:[c]:1"),
        True,
    ),
    (
        "aminothiazole",
        Chem.MolFromSmarts("[nX2;+0]1:[c]([NX3;H2,H1;+0]):[s]:[c]:[c]:1"),
        True,
    ),
    ("quinoline_isoquinoline", Chem.MolFromSmarts("[nX2;r6;+0]1:[c]:[c]:c2ccccc2:[c]:1"), True),
    ("pyridine", Chem.MolFromSmarts("[nX2;r6;+0]1:[c]:[c]:[c]:[c]:[c]:1"), True),
    (
        "aniline_indoline",
        Chem.MolFromSmarts("[NX3;H2,H1,H0;+0;!$(NC=[O,S]);!$(NS(=O))]-[c]"),
        False,
    ),
]

# SMARTS for asymmetric neutral ring-NH tautomer enumeration
_RING_NH_PATS: dict[str, Chem.Mol] = {
    "benzimidazole": Chem.MolFromSmarts("[nH]1:[c]:[nX2;+0]:[a]2:[a]:[a]:[a]:[a]:[a]:1:2"),
    "imidazole": Chem.MolFromSmarts("[nH]1:[c]:[nX2;+0]:[c;R1]:[c;R1]:1"),
    "indazole_1h": Chem.MolFromSmarts("[nH]1:[nX2;+0]:[c]:[a]2:[a]:[a]:[a]:[a]:[a]:1:2"),
    "indazole_2h": Chem.MolFromSmarts("[nX2;+0]1:[nH]:[c]:[a]2:[a]:[a]:[a]:[a]:[a]:1:2"),
    "pyrazole": Chem.MolFromSmarts("[nH]1:[nX2;+0]:[c]:[c;R1]:[c;R1]:1"),
    "pyridone_2": Chem.MolFromSmarts("O=[c]1:[nH]:[a]:[a]:[a]:[a]:1"),
    "hydroxypyridine_2": Chem.MolFromSmarts("[OX2H1]-[c]1:[nX2;+0]:[a]:[a]:[a]:[a]:1"),
    "pyridone_4": Chem.MolFromSmarts("O=[c]1:[a]:[a]:[nH]:[a]:[a]:1"),
    "hydroxypyridine_4": Chem.MolFromSmarts("[OX2H1]-[c]1:[a]:[a]:[nX2;+0]:[a]:[a]:1"),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def place_atom(
    a1: np.ndarray,
    a2: np.ndarray,
    a3: np.ndarray,
    bond_len: float,
    angle_deg: float,
    dihedral_deg: float,
) -> np.ndarray:
    """Place atom a4 from internal coordinates (bond a3-a4, angle a2-a3-a4, torsion a1-a2-a3-a4)."""
    b1 = a2 - a1
    b2 = a3 - a2
    b2_u = b2 / np.linalg.norm(b2)
    n1 = np.cross(b1, b2)
    n1_u = n1 / np.linalg.norm(n1)
    m1 = np.cross(n1_u, b2_u)
    ang = np.radians(180.0 - angle_deg)
    dih = np.radians(dihedral_deg)
    step = bond_len * (np.cos(ang) * b2_u + np.sin(ang) * (np.cos(dih) * m1 + np.sin(dih) * n1_u))
    return a3 + step


def build_planar_ace(
    r0: gemmi.Residue,
    all_pts: np.ndarray,
    other_mask: np.ndarray,
    ace_seq: int,
) -> tuple[gemmi.Residue, float]:
    """Build planar trans-peptide (omega=180 deg) ATOM ACE cap maximizing heavy-atom clearance."""
    p_n = np.array([r0["N"][0].pos.x, r0["N"][0].pos.y, r0["N"][0].pos.z], dtype=np.float64)
    p_ca = np.array([r0["CA"][0].pos.x, r0["CA"][0].pos.y, r0["CA"][0].pos.z], dtype=np.float64)
    p_c = np.array([r0["C"][0].pos.x, r0["C"][0].pos.y, r0["C"][0].pos.z], dtype=np.float64)
    other = all_pts[other_mask]

    best: tuple[float, np.ndarray, np.ndarray, np.ndarray] | None = None
    for phi in [-120.0] + [float(x) for x in range(-180, 180, 10)]:
        c_ace = place_atom(p_c, p_ca, p_n, 1.329, 121.7, phi)
        o_ace = place_atom(p_ca, p_n, c_ace, 1.229, 122.9, 0.0)
        ch3_ace = place_atom(p_ca, p_n, c_ace, 1.522, 116.6, 180.0)
        md = (
            min(float(np.min(np.linalg.norm(other - pt, axis=1))) for pt in (c_ace, o_ace, ch3_ace))
            if len(other) > 0
            else 99.0
        )
        if phi == -120.0 and md >= 2.5:
            best = (md, ch3_ace, c_ace, o_ace)
            break
        if best is None or md > best[0]:
            best = (md, ch3_ace, c_ace, o_ace)

    assert best is not None
    md_best, ch3_ace, c_ace, o_ace = best
    # Rare surface-tail fallback only if strict omega=180 still collides < 2.2 A
    if md_best < 2.2 and len(other) > 0:
        for phi in range(-180, 180, 15):
            c_ace2 = place_atom(p_c, p_ca, p_n, 1.329, 121.7, float(phi))
            for om in (150.0, -150.0, 120.0, -120.0, 0.0):
                ch3_2 = place_atom(p_ca, p_n, c_ace2, 1.522, 116.6, om)
                o_2 = place_atom(p_ca, p_n, c_ace2, 1.229, 122.9, om - 180.0)
                md = min(
                    float(np.min(np.linalg.norm(other - pt, axis=1))) for pt in (c_ace2, o_2, ch3_2)
                )
                if md > md_best:
                    md_best, ch3_ace, c_ace, o_ace = md, ch3_2, c_ace2, o_2
                if md_best >= 2.3:
                    break
            if md_best >= 2.3:
                break

    res = gemmi.Residue()
    res.name = "ACE"
    res.seqid = gemmi.SeqId(ace_seq, " ")
    res.entity_type = gemmi.EntityType.Polymer
    for aname, elem, pt in [("CH3", "C", ch3_ace), ("C", "C", c_ace), ("O", "O", o_ace)]:
        a = gemmi.Atom()
        a.name = aname
        a.element = gemmi.Element(elem)
        a.pos = gemmi.Position(float(pt[0]), float(pt[1]), float(pt[2]))
        a.occ = 1.0
        a.b_iso = 20.0
        res.add_atom(a)
    return res, md_best


def build_planar_nme(
    r_last: gemmi.Residue,
    all_pts: np.ndarray,
    other_mask: np.ndarray,
    nme_seq: int,
) -> tuple[gemmi.Residue, float]:
    """Build planar trans-peptide (omega=180 deg) ATOM NME cap with surface-clash fallback."""
    l_ca = np.array(
        [r_last["CA"][0].pos.x, r_last["CA"][0].pos.y, r_last["CA"][0].pos.z],
        dtype=np.float64,
    )
    l_c = np.array(
        [r_last["C"][0].pos.x, r_last["C"][0].pos.y, r_last["C"][0].pos.z],
        dtype=np.float64,
    )
    l_o = np.array(
        [r_last["O"][0].pos.x, r_last["O"][0].pos.y, r_last["O"][0].pos.z],
        dtype=np.float64,
    )
    other = all_pts[other_mask]

    p_n = place_atom(l_o, l_ca, l_c, 1.329, 116.6, 180.0)
    p_c = place_atom(l_ca, l_c, p_n, 1.449, 121.7, 180.0)
    md_best = (
        min(float(np.min(np.linalg.norm(other - pt, axis=1))) for pt in (p_n, p_c))
        if len(other) > 0
        else 99.0
    )

    if md_best < 2.3 and len(other) > 0:
        for d_n in (180.0, 165.0, -165.0, 150.0, -150.0):
            p_n2 = place_atom(l_o, l_ca, l_c, 1.329, 116.6, d_n)
            for om in (180.0, 150.0, -150.0, 120.0, -120.0, 90.0, -90.0, 60.0, -60.0, 0.0):
                p_c2 = place_atom(l_ca, l_c, p_n2, 1.449, 121.7, om)
                md = min(float(np.min(np.linalg.norm(other - pt, axis=1))) for pt in (p_n2, p_c2))
                if md > md_best:
                    md_best, p_n, p_c = md, p_n2, p_c2
                if md_best >= 2.3:
                    break
            if md_best >= 2.3:
                break

    res = gemmi.Residue()
    res.name = "NME"
    res.seqid = gemmi.SeqId(nme_seq, " ")
    res.entity_type = gemmi.EntityType.Polymer
    for aname, elem, pt in [("N", "N", p_n), ("C", "C", p_c)]:
        a = gemmi.Atom()
        a.name = aname
        a.element = gemmi.Element(elem)
        a.pos = gemmi.Position(float(pt[0]), float(pt[1]), float(pt[2]))
        a.occ = 1.0
        a.b_iso = 20.0
        res.add_atom(a)
    return res, md_best


def format_trackb_pdb(raw_pdb_text: str, segid_map: dict[str, str]) -> str:
    """Normalize OpenMM PDB output: ATOM for ACE/NME, explicit segids, 0 headers, clean TERs."""
    out_lines: list[str] = []
    for ln in raw_pdb_text.splitlines():
        if ln.startswith(("ATOM  ", "HETATM")):
            rname = ln[17:20].strip()
            rec_type = "ATOM  " if rname in ("ACE", "NME") else ln[:6]
            ch = ln[21]
            seg = segid_map.get(ch, "")
            padded = (rec_type + ln[6:]).ljust(80)
            if seg:
                padded = padded[:72] + f"{seg:<4s}" + padded[76:]
            out_lines.append(padded.rstrip())
        elif ln.startswith(("TER", "CONECT", "END")):
            out_lines.append(ln.rstrip())
    return "\n".join(out_lines) + "\n"


def _import_openmm() -> tuple[Any, Any, Any]:
    """Lazily import OpenMM modules so CLI --help works without the physics environment."""
    import openmm as mm
    import openmm.app as app
    import openmm.unit as unit

    return mm, app, unit


def openmm_holonomic_h_minimize(
    topology: Any,
    positions: Any,
    ff: Any,
    *,
    k_tether: float = 1.0e7,
    max_iterations: int = 500,
    threads: str = "1",
) -> tuple[np.ndarray, dict[tuple[str, int, str], float]]:
    """Run holonomic HBonds (rigidWater=False) + k=1e7 heavy tether + rigid parent restore."""
    mm, app, unit = _import_openmm()
    system = ff.createSystem(
        topology,
        nonbondedMethod=app.NoCutoff,
        constraints=app.HBonds,
        rigidWater=False,
    )
    nb = next(f for f in system.getForces() if isinstance(f, mm.NonbondedForce))
    res_charges: dict[tuple[str, int, str], float] = {}
    for atom in topology.atoms():
        q = nb.getParticleParameters(atom.index)[0].value_in_unit(unit.elementary_charge)
        key = (atom.residue.chain.id, int(atom.residue.id), atom.residue.name)
        res_charges[key] = res_charges.get(key, 0.0) + q

    pos0_nm = np.array(
        [[p.x, p.y, p.z] for p in positions.value_in_unit(unit.nanometer)],
        dtype=np.float64,
    )
    restraint = mm.CustomExternalForce("0.5 * k * ((x - x0)^2 + (y - y0)^2 + (z - z0)^2)")
    restraint.addGlobalParameter("k", float(k_tether))
    restraint.addPerParticleParameter("x0")
    restraint.addPerParticleParameter("y0")
    restraint.addPerParticleParameter("z0")

    heavy_idxs: set[int] = set()
    for atom in topology.atoms():
        if atom.element != app.element.hydrogen:
            heavy_idxs.add(atom.index)
            restraint.addParticle(atom.index, pos0_nm[atom.index].tolist())
    system.addForce(restraint)

    integrator = mm.VerletIntegrator(0.001 * unit.picoseconds)
    platform = mm.Platform.getPlatformByName("CPU")
    ctx = mm.Context(system, integrator, platform, {"Threads": threads})
    ctx.setPositions(positions)
    mm.LocalEnergyMinimizer.minimize(
        ctx,
        1.0 * unit.kilojoules_per_mole / unit.nanometer,
        max_iterations,
    )
    pos1_nm = np.array(
        [
            [p.x, p.y, p.z]
            for p in ctx.getState(getPositions=True).getPositions().value_in_unit(unit.nanometer)
        ],
        dtype=np.float64,
    )

    # Exact rigid parent-translation restore
    parent_map: dict[int, int] = {}
    for a1, a2 in topology.bonds():
        if a1.element == app.element.hydrogen and a2.element != app.element.hydrogen:
            parent_map[a1.index] = a2.index
        elif a2.element == app.element.hydrogen and a1.element != app.element.hydrogen:
            parent_map[a2.index] = a1.index

    restored_nm = pos1_nm.copy()
    for h_i in heavy_idxs:
        restored_nm[h_i] = pos0_nm[h_i]
    for h_idx, p_idx in parent_map.items():
        restored_nm[h_idx] = pos1_nm[h_idx] - (pos1_nm[p_idx] - pos0_nm[p_idx])

    return restored_nm, res_charges


_WORKER_FF_TIP3P: Any = None
_WORKER_FF_GBN2: Any = None


def _init_worker_ff() -> None:
    global _WORKER_FF_TIP3P, _WORKER_FF_GBN2
    _, app, _ = _import_openmm()
    _WORKER_FF_TIP3P = app.ForceField("amber14-all.xml", "amber14/tip3p.xml")
    _WORKER_FF_GBN2 = app.ForceField("amber14-all.xml", "implicit/gbn2.xml")


def process_single_receptor_s3(
    pdb_path_str: str,
    *,
    his51_state: str = "hid",
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Worker: cap, pH 4.8 protonate, holonomic H-minimize, write, and reload-verify 1 PDB."""
    mm, app, unit = _import_openmm()
    his51_variant, _ = resolve_his51_variant(his51_state)
    pdb_path = Path(pdb_path_str)
    pdb_id = pdb_path.stem
    target_dir = out_dir if out_dir is not None else PROT_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    out_path = target_dir / f"{pdb_id}.pdb"

    st = gemmi.read_structure(str(pdb_path))
    tracka_coords: dict[tuple[str, int, str, str], np.ndarray] = {}
    all_pts_list: list[list[float]] = []
    all_meta: list[tuple[str, int]] = []
    for ch in st[0]:
        for r in ch:
            for a in r:
                pt = np.array([a.pos.x, a.pos.y, a.pos.z], dtype=np.float64)
                tracka_coords[(ch.name, r.seqid.num, r.name.strip(), a.name.strip())] = pt
                all_pts_list.append(pt.tolist())
                all_meta.append((ch.name, r.seqid.num))
    all_pts = np.array(all_pts_list, dtype=np.float64)
    assert len(tracka_coords) == 1476, f"{pdb_id}: expected 1476 Track-A heavy atoms"

    capped_st = gemmi.Structure()
    capped_model = gemmi.Model("1")
    cap_specs = [("A", 49, 89), ("B", 15, 172)]
    min_cap_clear = 99.0
    for ch_id, ace_seq, nme_seq in cap_specs:
        src_ch = st[0][ch_id]
        new_ch = gemmi.Chain(ch_id)
        r0 = src_ch[0]
        rl = src_ch[-1]
        m0 = np.array([not (x[0] == ch_id and x[1] == r0.seqid.num) for x in all_meta])
        ml = np.array([not (x[0] == ch_id and x[1] == rl.seqid.num) for x in all_meta])
        r_ace, md_ace = build_planar_ace(r0, all_pts, m0, ace_seq)
        r_nme, md_nme = build_planar_nme(rl, all_pts, ml, nme_seq)
        min_cap_clear = min(min_cap_clear, md_ace, md_nme)

        new_ch.add_residue(r_ace)
        for r in src_ch:
            nr = r.clone()
            nr.entity_type = gemmi.EntityType.Polymer
            new_ch.add_residue(nr)
        new_ch.add_residue(r_nme)
        capped_model.add_chain(new_ch)
    capped_st.add_model(capped_model)

    raw_capped_lines: list[str] = []
    for ln in capped_st.make_pdb_string().splitlines():
        if ln.startswith("HETATM") and ln[17:20].strip() in ("ACE", "NME"):
            ln = "ATOM  " + ln[6:]
        if ln.startswith(("ATOM  ", "TER", "END")):
            raw_capped_lines.append(ln)
    capped_pdb_text = "\n".join(raw_capped_lines) + "\n"

    ff = _WORKER_FF_TIP3P or app.ForceField("amber14-all.xml", "amber14/tip3p.xml")
    ff_gbn2 = _WORKER_FF_GBN2 or app.ForceField("amber14-all.xml", "implicit/gbn2.xml")
    pdb_in = app.PDBFile(io.StringIO(capped_pdb_text))
    mod = app.Modeller(pdb_in.topology, pdb_in.positions)

    variants: list[str | None] = []
    for res in mod.topology.residues():
        cid = res.chain.id
        rnum = int(res.id)
        if cid == "B" and rnum == 51 and res.name == "HIS":
            variants.append(his51_variant)
        elif cid == "B" and rnum == 47 and res.name == "HIS":
            variants.append("HIP")
        elif res.name == "ASP" and (
            (cid == "B" and rnum in (75, 129)) or (cid == "A" and rnum == 83)
        ):
            variants.append("ASP")
        elif res.name == "CYS" and cid == "B" and rnum in (80, 143):
            variants.append("CYS")
        else:
            variants.append(None)

    mod.addHydrogens(ff, pH=4.8, variants=variants)
    restored_nm, _ = openmm_holonomic_h_minimize(mod.topology, mod.positions, ff, threads="1")

    buf = io.StringIO()
    app.PDBFile.writeFile(mod.topology, restored_nm * unit.nanometer, buf, keepIds=True)
    out_pdb_text = format_trackb_pdb(buf.getvalue(), {"A": "PROA", "B": "PROB"})
    out_path.write_text(out_pdb_text)

    # Reload-verify from written file on disk
    reloaded_text = out_path.read_text()
    count_oxt = sum(
        1
        for ln in reloaded_text.splitlines()
        if ln.startswith(("ATOM  ", "HETATM")) and ln[12:16].strip() == "OXT"
    )
    n_ter = sum(1 for ln in reloaded_text.splitlines() if ln.startswith("TER"))

    pdb_re = app.PDBFile(io.StringIO(reloaded_text))
    sys_re = ff.createSystem(
        pdb_re.topology,
        nonbondedMethod=app.NoCutoff,
        constraints=app.HBonds,
        rigidWater=False,
    )
    _ = ff_gbn2.createSystem(pdb_re.topology, nonbondedMethod=app.NoCutoff)

    nb_re = next(f for f in sys_re.getForces() if isinstance(f, mm.NonbondedForce))
    res_q: dict[tuple[str, int, str], float] = {}
    atoms_re = list(pdb_re.topology.atoms())
    pos_re_A = np.array(
        [[p.x, p.y, p.z] for p in pdb_re.positions.value_in_unit(unit.angstrom)],
        dtype=np.float64,
    )
    for atom in atoms_re:
        q = nb_re.getParticleParameters(atom.index)[0].value_in_unit(unit.elementary_charge)
        key = (atom.residue.chain.id, int(atom.residue.id), atom.residue.name)
        res_q[key] = res_q.get(key, 0.0) + q

    max_oh_nh = 0.0
    max_sh = 0.0
    for a1, a2 in pdb_re.topology.bonds():
        if a1.element == app.element.hydrogen and a2.element != app.element.hydrogen:
            h_i, p_i, p_el = a1.index, a2.index, a2.element.symbol
        elif a2.element == app.element.hydrogen and a1.element != app.element.hydrogen:
            h_i, p_i, p_el = a2.index, a1.index, a1.element.symbol
        else:
            continue
        d_a = float(np.linalg.norm(pos_re_A[h_i] - pos_re_A[p_i]))
        if p_el in ("O", "N"):
            max_oh_nh = max(max_oh_nh, d_a)
        elif p_el == "S":
            max_sh = max(max_sh, d_a)

    # Exact Track-A heavy-atom drift check on reloaded PDB
    reloaded_st = gemmi.read_structure(str(out_path))
    matched_tracka = 0
    max_drift = 0.0
    for ch in reloaded_st[0]:
        for r in ch:
            if r.name.strip() in ("ACE", "NME"):
                continue
            for a in r:
                if a.is_hydrogen():
                    continue
                key = (ch.name, r.seqid.num, r.name.strip(), a.name.strip())
                ref_pt = tracka_coords[key]
                cur_pt = np.array([a.pos.x, a.pos.y, a.pos.z], dtype=np.float64)
                drift = float(np.linalg.norm(cur_pt - ref_pt))
                max_drift = max(max_drift, drift)
                matched_tracka += 1

    # RDKit sanitization check
    rd_no_prox = Chem.MolFromPDBBlock(
        reloaded_text, sanitize=True, removeHs=False, proximityBonding=False
    )
    rd_prox = Chem.MolFromPDBBlock(
        reloaded_text, sanitize=True, removeHs=False, proximityBonding=True
    )

    return {
        "pdb_id": pdb_id,
        "his51_state": his51_state.strip().lower(),
        "n_atoms": pdb_re.topology.getNumAtoms(),
        "n_ter": n_ter,
        "count_oxt": count_oxt,
        "q_his51": round(res_q[("B", 51, "HIS")], 6),
        "q_his47": round(res_q[("B", 47, "HIS")], 6),
        "q_glu88": round(res_q[("A", 88, "GLU")], 6),
        "q_asp75": round(res_q[("B", 75, "ASP")], 6),
        "q_asp83": round(res_q[("A", 83, "ASP")], 6),
        "q_asp129": round(res_q[("B", 129, "ASP")], 6),
        "max_oh_nh_A": round(max_oh_nh, 6),
        "max_sh_A": round(max_sh, 6),
        "matched_tracka_heavy": matched_tracka,
        "max_tracka_heavy_drift_A": max_drift,
        "min_cap_clear_A": round(min_cap_clear, 4),
        "rdkit_sanitize_ok": rd_no_prox is not None,
        "rdkit_prox_bond_ok": rd_prox is not None,
    }


def _deprot_cooh(smi: str) -> tuple[str, int, int]:
    rw = Chem.RWMol(Chem.MolFromSmiles(smi))
    ms = rw.GetSubstructMatches(_PAT_COOH)
    if not ms:
        raise ValueError(f"No carboxylic acid OH found in {smi}")
    o_idx = int(ms[0][2])
    at = rw.GetAtomWithIdx(o_idx)
    at.SetFormalCharge(-1)
    at.SetNumExplicitHs(0)
    at.SetNoImplicit(True)
    at.UpdatePropertyCache()
    out = rw.GetMol()
    Chem.SanitizeMol(out)
    Chem.AssignStereochemistry(out, cleanIt=True, force=True)
    return (
        Chem.MolToSmiles(out, isomericSmiles=True, canonical=True),
        int(Chem.GetFormalCharge(out)),
        o_idx,
    )


def _deprot_arom_nh_plus(smi: str) -> tuple[str, int, int]:
    rw = Chem.RWMol(Chem.MolFromSmiles(smi))
    ms = rw.GetSubstructMatches(_PAT_NH_PLUS_AROM)
    if not ms:
        raise ValueError(f"No aromatic [nH+] found in {smi}")
    n_idx = int(ms[0][0])
    at = rw.GetAtomWithIdx(n_idx)
    at.SetFormalCharge(0)
    at.SetNumExplicitHs(max(0, at.GetNumExplicitHs() - 1))
    at.SetNoImplicit(False)
    at.UpdatePropertyCache()
    out = rw.GetMol()
    Chem.SanitizeMol(out)
    Chem.AssignStereochemistry(out, cleanIt=True, force=True)
    return (
        Chem.MolToSmiles(out, isomericSmiles=True, canonical=True),
        int(Chem.GetFormalCharge(out)),
        n_idx,
    )


def _prot_best_base(smi: str) -> tuple[str, int, int, str]:
    rw = Chem.RWMol(Chem.MolFromSmiles(smi))
    dmat = Chem.GetDistanceMatrix(rw)
    pos_idxs = [a.GetIdx() for a in rw.GetAtoms() if a.GetFormalCharge() > 0]
    chosen: tuple[float, int, int, str, bool] | None = None

    for cls_name, pat, is_arom in _BASE_SITES:
        matches = rw.GetSubstructMatches(pat)
        if not matches:
            continue
        cands: list[tuple[float, int, int, str, bool]] = []
        for mt in matches:
            idx = int(mt[0])
            if rw.GetAtomWithIdx(idx).GetFormalCharge() != 0:
                continue
            md = min((float(dmat[idx][p]) for p in pos_idxs), default=99.0)
            cands.append((md, -idx, idx, cls_name, is_arom))
        if cands:
            cands.sort(reverse=True)
            best = cands[0]
            if best[0] > 3.0 or chosen is None:
                chosen = best
                if best[0] > 3.0:
                    break

    if chosen is None:
        raise ValueError(f"No unprotonated pKa 4-6 base site found in {smi}")
    _, _, idx, cls_name, is_arom = chosen
    at = rw.GetAtomWithIdx(idx)
    at.SetFormalCharge(1)
    if is_arom:
        at.SetNumExplicitHs(at.GetNumExplicitHs() + 1)
    else:
        at.SetNumExplicitHs(0)
        at.SetNoImplicit(False)
    at.UpdatePropertyCache()
    out = rw.GetMol()
    Chem.SanitizeMol(out)
    Chem.AssignStereochemistry(out, cleanIt=True, force=True)
    return (
        Chem.MolToSmiles(out, isomericSmiles=True, canonical=True),
        int(Chem.GetFormalCharge(out)),
        idx,
        cls_name,
    )


def build_protomer_pairs_175(df_b400: pd.DataFrame) -> dict[str, Any]:
    """Build exact site-specific (Q_deprot, Q_prot) pairs across the 175 true pKa 4-6 targets."""
    sub = df_b400[df_b400["needs_dual_protomer_tracking"].astype(bool)].copy()
    sub = sub[~sub["ligand_id"].isin(EXCLUDED_APROTIC_TETRAZOLES)].copy()
    sub = sub.sort_values("ligand_id")

    entries: dict[str, dict[str, Any]] = {}
    stratum_counts: dict[str, int] = {
        "acid_neutral_pair_(-1,0)": 0,
        "zwitterion_cation_pair_(0_zwit,+1)": 0,
        "monobase_pair_(0,+1)": 0,
        "polybase_pair_(+1,+2)_or_(+2,+3)": 0,
    }
    charge_pair_counts: dict[str, int] = {}

    for _, row in sub.iterrows():
        lid = str(row["ligand_id"])
        smi_ph48 = str(row["smiles_ph48"])
        q0 = int(row["formal_charge_ph48"])
        classes = [c for c in str(row["pka4_6_ambiguous_classes"]).split(";") if c and c != "nan"]
        m0 = Chem.MolFromSmiles(smi_ph48)
        assert m0 is not None
        ha0 = m0.GetNumHeavyAtoms()
        n_aliph_plus = sum(
            1
            for a in m0.GetAtoms()
            if a.GetAtomicNum() == 7 and a.GetFormalCharge() == 1 and not a.GetIsAromatic()
        )
        n_arom_plus = sum(
            1
            for a in m0.GetAtoms()
            if a.GetAtomicNum() == 7 and a.GetFormalCharge() == 1 and a.GetIsAromatic()
        )

        is_zwit_deprot = False
        if bool(row["has_carboxylic_acid"]):
            s_dep, q_dep, atom_idx = _deprot_cooh(smi_ph48)
            s_prot, q_prot = smi_ph48, q0
            toggled_cls = "carboxylic_acid"
            canonical_is_prot = True
            if q0 == 0:
                category = "acid_neutral_pair"
                stratum_counts["acid_neutral_pair_(-1,0)"] += 1
            else:
                category = "zwitterion_cation_pair"
                is_zwit_deprot = True
                stratum_counts["zwitterion_cation_pair_(0_zwit,+1)"] += 1
        elif n_aliph_plus == 0 and n_arom_plus == 1 and lid not in HISTAMINE_DISTAL_BASE_LEADS:
            s_dep, q_dep, atom_idx = _deprot_arom_nh_plus(smi_ph48)
            s_prot, q_prot = smi_ph48, q0
            if "benzimidazole" in classes:
                toggled_cls = "benzimidazole"
            elif "imidazole" in classes:
                toggled_cls = "imidazole"
            else:
                toggled_cls = "aminopyridine"
            canonical_is_prot = True
            category = "monobase_pair"
            stratum_counts["monobase_pair_(0,+1)"] += 1
        elif n_aliph_plus >= 1 and n_arom_plus >= 1:
            s_dep, q_dep, atom_idx = _deprot_arom_nh_plus(smi_ph48)
            s_prot, q_prot = smi_ph48, q0
            if "benzimidazole" in classes:
                toggled_cls = "benzimidazole"
            elif "imidazole" in classes:
                toggled_cls = "imidazole"
            else:
                toggled_cls = "aminopyridine"
            canonical_is_prot = True
            category = "polybase_pair"
            stratum_counts["polybase_pair_(+1,+2)_or_(+2,+3)"] += 1
        else:
            s_dep, q_dep = smi_ph48, q0
            s_prot, q_prot, atom_idx, toggled_cls = _prot_best_base(smi_ph48)
            canonical_is_prot = False
            if q0 == 0:
                category = "monobase_pair"
                stratum_counts["monobase_pair_(0,+1)"] += 1
            else:
                category = "polybase_pair"
                stratum_counts["polybase_pair_(+1,+2)_or_(+2,+3)"] += 1

        # Strict chemical validation of both states
        m_dep = Chem.MolFromSmiles(s_dep)
        m_prot = Chem.MolFromSmiles(s_prot)
        assert m_dep is not None and m_prot is not None
        assert m_dep.GetNumHeavyAtoms() == ha0 and m_prot.GetNumHeavyAtoms() == ha0
        assert int(Chem.GetFormalCharge(m_dep)) == q_dep
        assert int(Chem.GetFormalCharge(m_prot)) == q_prot
        assert q_prot == q_dep + 1, f"{lid}: expected q_prot==q_deprot+1, got {(q_dep, q_prot)}"
        assert s_dep != s_prot, f"{lid}: deprot and prot SMILES identical"
        assert smi_ph48 in (s_dep, s_prot), f"{lid}: canonical smiles_ph48 missing from pair"

        pair_key = f"({q_dep:+d},{q_prot:+d})"
        charge_pair_counts[pair_key] = charge_pair_counts.get(pair_key, 0) + 1
        entries[lid] = {
            "ligand_id": lid,
            "category": category,
            "is_zwitterion_deprot": is_zwit_deprot,
            "pka4_6_ambiguous_classes": classes,
            "toggled_site_class": toggled_cls,
            "toggled_atom_idx": atom_idx,
            "canonical_ph48_smiles": smi_ph48,
            "canonical_ph48_charge": q0,
            "canonical_is_prot": canonical_is_prot,
            "q_deprot": q_dep,
            "smiles_deprot": s_dep,
            "q_prot": q_prot,
            "smiles_prot": s_prot,
        }

    assert len(entries) == 175, f"Expected 175 protomer pairs, got {len(entries)}"
    assert "blind_challenge_228" not in entries and "blind_challenge_253" not in entries
    assert stratum_counts["acid_neutral_pair_(-1,0)"] == 5
    assert stratum_counts["zwitterion_cation_pair_(0_zwit,+1)"] == 5
    assert stratum_counts["monobase_pair_(0,+1)"] == 50
    assert stratum_counts["polybase_pair_(+1,+2)_or_(+2,+3)"] == 115

    return {
        "protocol": "PLAN v3.1 Local S3 (RQ-1)",
        "source_csv": str(M4_CSV.relative_to(ROOT)),
        "source_csv_sha256": sha256_file(M4_CSV),
        "excluded_aprotic_tetrazoles": sorted(EXCLUDED_APROTIC_TETRAZOLES),
        "n_targets": len(entries),
        "stratum_counts": stratum_counts,
        "charge_pair_counts": dict(sorted(charge_pair_counts.items())),
        "ranking_policy": (
            "Cross-charge (Q_deprot vs Q_prot) selection MUST use charge-invariant consensus "
            "(SuCOS + S1-IFP + Gnina CNNscore + PB-27); NEVER raw cross-charge OrbMol-v2 energies."
        ),
        "protomer_pairs": entries,
    }


def _single_step_ring_nh_flips(smi: str) -> list[tuple[str, str]]:
    """Return list of (flipped_canonical_isomeric_smiles, motif_class) for 1-site ring-NH flips."""
    m0 = Chem.MolFromSmiles(smi)
    if m0 is None:
        return []
    q0 = int(Chem.GetFormalCharge(m0))
    f0 = rdMolDescriptors.CalcMolFormula(m0)
    ha0 = m0.GetNumHeavyAtoms()
    c0 = Chem.MolToSmiles(m0, isomericSmiles=True, canonical=True)
    out_list: list[tuple[str, str]] = []

    def _collect(rw: Chem.RWMol, cls_label: str) -> None:
        try:
            mol = rw.GetMol()
            Chem.SanitizeMol(mol)
            Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
            if int(Chem.GetFormalCharge(mol)) != q0:
                return
            if mol.GetNumHeavyAtoms() != ha0 or rdMolDescriptors.CalcMolFormula(mol) != f0:
                return
            ps = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
            if ps != c0:
                out_list.append((ps, cls_label))
        except Exception:
            return

    for key in ("benzimidazole", "imidazole"):
        for mt in m0.GetSubstructMatches(_RING_NH_PATS[key]):
            rw = Chem.RWMol(m0)
            Chem.Kekulize(rw, clearAromaticFlags=True)
            n1, c2, n3 = mt[0], mt[1], mt[2]
            rw.GetAtomWithIdx(n1).SetNumExplicitHs(0)
            rw.GetAtomWithIdx(n1).SetNoImplicit(True)
            rw.GetAtomWithIdx(n3).SetNumExplicitHs(1)
            rw.GetAtomWithIdx(n3).SetNoImplicit(True)
            rw.GetBondBetweenAtoms(n1, c2).SetBondType(Chem.BondType.DOUBLE)
            rw.GetBondBetweenAtoms(c2, n3).SetBondType(Chem.BondType.SINGLE)
            _collect(rw, key)

    for mt in m0.GetSubstructMatches(_RING_NH_PATS["pyrazole"]):
        rw = Chem.RWMol(m0)
        Chem.Kekulize(rw, clearAromaticFlags=True)
        n1, n2, c3, c4, c5 = mt
        rw.GetAtomWithIdx(n1).SetNumExplicitHs(0)
        rw.GetAtomWithIdx(n1).SetNoImplicit(True)
        rw.GetAtomWithIdx(n2).SetNumExplicitHs(1)
        rw.GetAtomWithIdx(n2).SetNoImplicit(True)
        for u, v, bt in (
            (n1, n2, Chem.BondType.SINGLE),
            (n2, c3, Chem.BondType.SINGLE),
            (c3, c4, Chem.BondType.DOUBLE),
            (c4, c5, Chem.BondType.SINGLE),
            (c5, n1, Chem.BondType.DOUBLE),
        ):
            rw.GetBondBetweenAtoms(u, v).SetBondType(bt)
        _collect(rw, "pyrazole")

    for key in ("indazole_1h", "indazole_2h"):
        for mt in m0.GetSubstructMatches(_RING_NH_PATS[key]):
            n1, n2, c3, c3a, a4, a5, a6, a7, c7a = mt
            rw = Chem.RWMol(m0)
            Chem.Kekulize(rw, clearAromaticFlags=True)
            if key == "indazole_1h":
                rw.GetAtomWithIdx(n1).SetNumExplicitHs(0)
                rw.GetAtomWithIdx(n1).SetNoImplicit(True)
                rw.GetAtomWithIdx(n2).SetNumExplicitHs(1)
                rw.GetAtomWithIdx(n2).SetNoImplicit(True)
                bonds = (
                    (n1, n2, Chem.BondType.SINGLE),
                    (n2, c3, Chem.BondType.SINGLE),
                    (c3, c3a, Chem.BondType.DOUBLE),
                    (c3a, c7a, Chem.BondType.SINGLE),
                    (c7a, n1, Chem.BondType.DOUBLE),
                    (c3a, a4, Chem.BondType.SINGLE),
                    (a4, a5, Chem.BondType.DOUBLE),
                    (a5, a6, Chem.BondType.SINGLE),
                    (a6, a7, Chem.BondType.DOUBLE),
                    (a7, c7a, Chem.BondType.SINGLE),
                )
            else:
                rw.GetAtomWithIdx(n2).SetNumExplicitHs(0)
                rw.GetAtomWithIdx(n2).SetNoImplicit(True)
                rw.GetAtomWithIdx(n1).SetNumExplicitHs(1)
                rw.GetAtomWithIdx(n1).SetNoImplicit(True)
                bonds = (
                    (n1, n2, Chem.BondType.SINGLE),
                    (n2, c3, Chem.BondType.DOUBLE),
                    (c3, c3a, Chem.BondType.SINGLE),
                    (c3a, c7a, Chem.BondType.DOUBLE),
                    (c7a, n1, Chem.BondType.SINGLE),
                    (c3a, a4, Chem.BondType.SINGLE),
                    (a4, a5, Chem.BondType.DOUBLE),
                    (a5, a6, Chem.BondType.SINGLE),
                    (a6, a7, Chem.BondType.DOUBLE),
                    (a7, c7a, Chem.BondType.SINGLE),
                )
            for u, v, bt in bonds:
                b = rw.GetBondBetweenAtoms(u, v)
                if b is not None:
                    b.SetBondType(bt)
            _collect(rw, "indazole")

    for key in ("pyridone_2", "hydroxypyridine_2", "pyridone_4", "hydroxypyridine_4"):
        for mt in m0.GetSubstructMatches(_RING_NH_PATS[key]):
            rw = Chem.RWMol(m0)
            Chem.Kekulize(rw, clearAromaticFlags=True)
            if key == "pyridone_2":
                o, c2, n = mt[0], mt[1], mt[2]
                rw.GetAtomWithIdx(n).SetNumExplicitHs(0)
                rw.GetAtomWithIdx(n).SetNoImplicit(True)
                rw.GetAtomWithIdx(o).SetNumExplicitHs(1)
                rw.GetAtomWithIdx(o).SetNoImplicit(True)
                rw.GetBondBetweenAtoms(o, c2).SetBondType(Chem.BondType.SINGLE)
                rw.GetBondBetweenAtoms(c2, n).SetBondType(Chem.BondType.DOUBLE)
            elif key == "hydroxypyridine_2":
                o, c2, n = mt[0], mt[1], mt[2]
                rw.GetAtomWithIdx(o).SetNumExplicitHs(0)
                rw.GetAtomWithIdx(o).SetNoImplicit(True)
                rw.GetAtomWithIdx(n).SetNumExplicitHs(1)
                rw.GetAtomWithIdx(n).SetNoImplicit(True)
                rw.GetBondBetweenAtoms(o, c2).SetBondType(Chem.BondType.DOUBLE)
                rw.GetBondBetweenAtoms(c2, n).SetBondType(Chem.BondType.SINGLE)
            elif key == "pyridone_4":
                o, c4, a3, a2, n, a6, a5 = mt
                rw.GetAtomWithIdx(n).SetNumExplicitHs(0)
                rw.GetAtomWithIdx(n).SetNoImplicit(True)
                rw.GetAtomWithIdx(o).SetNumExplicitHs(1)
                rw.GetAtomWithIdx(o).SetNoImplicit(True)
                for u, v, bt in (
                    (o, c4, Chem.BondType.SINGLE),
                    (c4, a3, Chem.BondType.DOUBLE),
                    (a3, a2, Chem.BondType.SINGLE),
                    (a2, n, Chem.BondType.DOUBLE),
                    (n, a6, Chem.BondType.SINGLE),
                    (a6, a5, Chem.BondType.DOUBLE),
                    (a5, c4, Chem.BondType.SINGLE),
                ):
                    rw.GetBondBetweenAtoms(u, v).SetBondType(bt)
            elif key == "hydroxypyridine_4":
                o, c4, a3, a2, n, a6, a5 = mt
                rw.GetAtomWithIdx(o).SetNumExplicitHs(0)
                rw.GetAtomWithIdx(o).SetNoImplicit(True)
                rw.GetAtomWithIdx(n).SetNumExplicitHs(1)
                rw.GetAtomWithIdx(n).SetNoImplicit(True)
                for u, v, bt in (
                    (o, c4, Chem.BondType.DOUBLE),
                    (c4, a3, Chem.BondType.SINGLE),
                    (a3, a2, Chem.BondType.DOUBLE),
                    (a2, n, Chem.BondType.SINGLE),
                    (n, a6, Chem.BondType.SINGLE),
                    (a6, a5, Chem.BondType.DOUBLE),
                    (a5, c4, Chem.BondType.SINGLE),
                ):
                    rw.GetBondBetweenAtoms(u, v).SetBondType(bt)
            _collect(rw, "pyridone_hydroxypyridine")

    return out_list


def enumerate_ring_nh_tautomers(smi: str) -> tuple[list[str], list[str]]:
    """BFS closure of asymmetric neutral ring-NH tautomers preserving formal charge Q."""
    m0 = Chem.MolFromSmiles(smi)
    assert m0 is not None
    c0 = Chem.MolToSmiles(m0, isomericSmiles=True, canonical=True)
    visited: set[str] = {c0}
    queue: list[str] = [c0]
    classes: set[str] = set()
    while queue and len(visited) < 16:
        cur = queue.pop(0)
        for nxt, cls_label in _single_step_ring_nh_flips(cur):
            classes.add(cls_label)
            if nxt not in visited:
                visited.add(nxt)
                queue.append(nxt)
    # Keep canonical base smiles first, followed by sorted distinct tautomers
    others = sorted(s for s in visited if s != c0)
    return [c0, *others], sorted(classes)


def build_ring_nh_tautomers_blind400(
    df_b400: pd.DataFrame,
    protomer_data: dict[str, Any],
) -> dict[str, Any]:
    """Enumerate asymmetric neutral ring-NH tautomers with identical Q across Blind-400."""
    ph48_targets: dict[str, dict[str, Any]] = {}
    ph48_by_class: dict[str, int] = {}

    for _, row in df_b400.sort_values("ligand_id").iterrows():
        lid = str(row["ligand_id"])
        smi = str(row["smiles_ph48"])
        q = int(row["formal_charge_ph48"])
        tauts, clss = enumerate_ring_nh_tautomers(smi)
        if len(tauts) >= 2:
            # Verify identical formal charge Q across all enumerated tautomers
            for ts in tauts:
                mt = Chem.MolFromSmiles(ts)
                assert mt is not None and int(Chem.GetFormalCharge(mt)) == q
            ph48_targets[lid] = {
                "ligand_id": lid,
                "formal_charge": q,
                "canonical_ph48_smiles": smi,
                "tautomer_classes": clss,
                "n_tautomers": len(tauts),
                "tautomers": tauts,
            }
            for c in clss:
                ph48_by_class[c] = ph48_by_class.get(c, 0) + 1

    # Also enumerate deprotonated-state neutral imidazole/benzimidazole ring-NH tautomers
    # for the 175 protomer-pair targets whose canonical pH 4.8 state had [nH+].
    deprot_extra: dict[str, dict[str, Any]] = {}
    deprot_by_class: dict[str, int] = {}
    for lid, rec in sorted(protomer_data["protomer_pairs"].items()):
        if not rec["canonical_is_prot"]:
            continue
        smi_dep = rec["smiles_deprot"]
        q_dep = int(rec["q_deprot"])
        tauts, clss = enumerate_ring_nh_tautomers(smi_dep)
        if len(tauts) >= 2:
            for ts in tauts:
                mt = Chem.MolFromSmiles(ts)
                assert mt is not None and int(Chem.GetFormalCharge(mt)) == q_dep
            deprot_extra[lid] = {
                "ligand_id": lid,
                "formal_charge_deprot": q_dep,
                "smiles_deprot": smi_dep,
                "tautomer_classes": clss,
                "n_tautomers": len(tauts),
                "tautomers": tauts,
            }
            for c in clss:
                deprot_by_class[c] = deprot_by_class.get(c, 0) + 1

    return {
        "protocol": "PLAN v3.1 Local S3 (RQ-1)",
        "source_csv": str(M4_CSV.relative_to(ROOT)),
        "source_csv_sha256": sha256_file(M4_CSV),
        "classes_enumerated": [
            "imidazole",
            "benzimidazole",
            "pyrazole",
            "indazole",
            "pyridone_hydroxypyridine",
        ],
        "n_blind400_scanned": len(df_b400),
        "n_ph48_asymmetric_targets": len(ph48_targets),
        "ph48_counts_by_class": dict(sorted(ph48_by_class.items())),
        "n_deprot_state_asymmetric_targets": len(deprot_extra),
        "deprot_counts_by_class": dict(sorted(deprot_by_class.items())),
        "targets": ph48_targets,
        "deprot_protomer_state_targets": deprot_extra,
    }


def main(argv: Sequence[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    his51_variant, expected_q_his51 = resolve_his51_variant(args.his51_state)
    t0 = time.time()
    # 1. Enforce read-only chmod 0444 on all 154 receptors_154/*.pdb
    rec_paths = sorted(REC154_DIR.glob("*.pdb"))
    assert len(rec_paths) == 154, f"Expected 154 receptors_154/*.pdb, got {len(rec_paths)}"
    for p in rec_paths:
        mode = stat.S_IMODE(os.stat(p).st_mode)
        if mode != 0o444:
            os.chmod(p, 0o444)
        assert stat.S_IMODE(os.stat(p).st_mode) == 0o444

    PROT_DIR.mkdir(parents=True, exist_ok=True)

    # 2. Build 154/154 Track-B pH 4.8 protonated receptors in parallel
    n_workers = min(12, max(1, (os.cpu_count() or 8) - 2))
    print(
        f"[Local S3] Building 154 Track-B pH 4.8 receptors (B:HIS51={his51_variant}) "
        f"across {n_workers} CPU workers...",
        flush=True,
    )
    results: list[dict[str, Any]] = []
    mp_ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=n_workers,
        mp_context=mp_ctx,
        initializer=_init_worker_ff,
    ) as pool:
        futs = [
            pool.submit(process_single_receptor_s3, str(p), his51_state=args.his51_state)
            for p in rec_paths
        ]
        for done_i, fut in enumerate(as_completed(futs), 1):
            results.append(fut.result())
            if done_i % 30 == 0 or done_i == len(rec_paths):
                print(
                    f"[Local S3]   completed {done_i}/{len(rec_paths)} ({time.time() - t0:.1f}s)",
                    flush=True,
                )
    results.sort(key=lambda r: r["pdb_id"])

    # 3. Verify ALL Gate S3 receptor invariants
    prot_files = sorted(PROT_DIR.glob("*.pdb"))
    count_oxt_total = sum(r["count_oxt"] for r in results)
    global_max_oh_nh = max(r["max_oh_nh_A"] for r in results)
    global_max_sh = max(r["max_sh_A"] for r in results)
    global_max_drift = max(r["max_tracka_heavy_drift_A"] for r in results)
    all_rdkit_ok = all(r["rdkit_sanitize_ok"] for r in results)
    n_rdkit_prox_ok = sum(1 for r in results if r["rdkit_prox_bond_ok"])
    min_cap_clear = min(r["min_cap_clear_A"] for r in results)

    assert len(prot_files) == 154, f"Expected 154 prot files, got {len(prot_files)}"
    assert count_oxt_total == 0, f"Found {count_oxt_total} OXT atoms"
    assert all(
        abs(r["q_his51"] - expected_q_his51) < 1e-4
        and abs(r["q_his47"] - 1.0) < 1e-4
        and abs(r["q_glu88"] - (-1.0)) < 1e-4
        and abs(r["q_asp75"] - (-1.0)) < 1e-4
        and abs(r["q_asp83"] - (-1.0)) < 1e-4
        and abs(r["q_asp129"] - (-1.0)) < 1e-4
        for r in results
    ), "Charge invariant failed on one or more receptors"
    assert all(r["matched_tracka_heavy"] == 1476 for r in results)
    assert all(r["n_ter"] == 2 for r in results), "Expected exact 2 TERs per Track-B PDB"
    assert global_max_oh_nh <= 1.02, f"global_max_oh_nh={global_max_oh_nh} > 1.02 A"
    assert global_max_sh <= 1.35, f"global_max_sh={global_max_sh} > 1.35 A"
    assert global_max_drift == 0.0, f"global_max_drift={global_max_drift} != 0.0 A"
    assert all_rdkit_ok, "RDKit sanitize failed on one or more receptors"

    # 4. Build protomer_pairs_175.json and ring_nh_tautomers_blind400.json
    df_all = pd.read_csv(M4_CSV)
    df_b400 = df_all[df_all["dataset"] == "blind400"].copy()
    assert len(df_b400) == 400

    protomer_data = build_protomer_pairs_175(df_b400)
    tautomer_data = build_ring_nh_tautomers_blind400(df_b400, protomer_data)

    # Assert Gate S3 protomer invariants BEFORE writing
    pp = protomer_data["protomer_pairs"]
    assert len(pp) == 175
    assert "blind_challenge_228" not in pp and "blind_challenge_253" not in pp

    PROTOMER_JSON.write_text(json.dumps(protomer_data, indent=2) + "\n")
    TAUTOMER_JSON.write_text(json.dumps(tautomer_data, indent=2) + "\n")

    dt = time.time() - t0
    print(f"[ASSERT Gate S3] PASS in {dt:.1f}s:")
    print("  receptors_154 chmod 0444: 154/154 locked")
    print(f"  receptors_prot_ph48: {len(prot_files)}/154, OXT={count_oxt_total}, 2 TERs/file")
    print(
        f"  charges: 154/154 B:HIS51={expected_q_his51:+.1f} ({his51_variant}), "
        "B:HIS47=+1.0, A:GLU88=-1.0, ASP75/83/129=-1.0"
    )
    print(
        f"  bonds: global_max_OH_NH={global_max_oh_nh:.6f} A (<=1.02), "
        f"global_max_SH={global_max_sh:.6f} A (<=1.35)"
    )
    print(
        f"  drift: global_max_trackA_heavy_drift={global_max_drift:.6e} A (==0.0), "
        f"min_cap_clear={min_cap_clear:.3f} A"
    )
    print(
        f"  RDKit sanitize: 154/154 (proximityBonding=False), "
        f"{n_rdkit_prox_ok}/154 (proximityBonding=True)"
    )
    print(f"  protomer_pairs_175.json: {len(pp)} targets, strata={protomer_data['stratum_counts']}")
    print(
        f"  ring_nh_tautomers_blind400.json: "
        f"pH4.8={tautomer_data['n_ph48_asymmetric_targets']} "
        f"({tautomer_data['ph48_counts_by_class']}), "
        f"deprot_state={tautomer_data['n_deprot_state_asymmetric_targets']} "
        f"({tautomer_data['deprot_counts_by_class']})"
    )


if __name__ == "__main__":
    main()
