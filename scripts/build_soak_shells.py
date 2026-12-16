#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Local S4 (PLAN v3.1): 6-Span ACE/NME-Capped 7H2O Symmetry Wall (Chains D..I)
and 154/154 Composite Crystal-Soaking Assemblies (receptors_soak_ph48/).

Owned outputs:
  - data/holo_library/p4322_symwall_6span_capped.pdb
  - data/holo_library/receptors_soak_ph48/<PDB>.pdb (154 files)

Never modifies contents of data/holo_library/receptors_154/*.pdb.
"""

from __future__ import annotations

import argparse
import io
import json
import multiprocessing
import os
import sys
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import gemmi
import numpy as np
from rdkit import Chem, RDLogger

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from prepare_protomers import (  # noqa: E402
    format_trackb_pdb,
    openmm_holonomic_h_minimize,
    place_atom,
    resolve_his51_variant,
)


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for S4 composite crystal-soak shell assembly."""
    parser = argparse.ArgumentParser(
        description=(
            "Build 6-span ACE/NME-capped P4322 symmetry wall and 154 composite "
            "pH 4.8 crystal-soak assemblies."
        )
    )
    parser.add_argument(
        "--his51-state",
        choices=("hid", "hip"),
        default="hid",
        help=(
            "Protonation state for catalytic B:HIS51 (default: 'hid' preserves frozen Track-2 "
            "replay and tracked receptors_soak_ph48/*.pdb; 'hip' assigns +1 HIP inside OpenMM)."
        ),
    )
    return parser


RDLogger.DisableLog("rdApp.*")

HOLO_DIR = ROOT / "data" / "holo_library"
REC154_DIR = HOLO_DIR / "receptors_154"
PROT_DIR = HOLO_DIR / "receptors_prot_ph48"
SOAK_DIR = HOLO_DIR / "receptors_soak_ph48"
SYMWALL_PDB = HOLO_DIR / "p4322_symwall_6span_capped.pdb"
TRIMMED80_PDB = HOLO_DIR / "p4322_symmetry_wall_trimmed80.pdb"
WATER_MANIFEST_JSON = HOLO_DIR / "water_manifest_154.json"
CATALOG_JSON = HOLO_DIR / "s1_holo_catalog.json"
ALIGNED_LIG_DIR = HOLO_DIR / "aligned_s1_ligands"
RAW_7H2O_CIF = (
    HOLO_DIR / "mmcif_categorized" / "holo_s1_orthosteric" / "closed" / "P4322" / "7H2O_UWD.cif.gz"
)

TIER1_WATER_ORDER: tuple[tuple[str, int], ...] = (
    ("W01", 1),
    ("W02", 2),
    ("W03", 3),
    ("W04", 4),
    ("W07", 7),
)

SEGID_MAP_SOAK: dict[str, str] = {
    "A": "PROA",
    "B": "PROB",
    "D": "SYMW",
    "E": "SYMW",
    "F": "SYMW",
    "G": "SYMW",
    "H": "SYMW",
    "I": "SYMW",
    "W": "SWAT",
}

_WORKER_FF_TIP3P: Any = None
_WORKER_FF_GBN2: Any = None
_WORKER_SYMWALL_LINES: list[str] = []


def _import_openmm() -> tuple[Any, Any, Any]:
    """Lazily import OpenMM modules so CLI --help works without the physics environment."""
    import openmm as mm
    import openmm.app as app
    import openmm.unit as unit

    return mm, app, unit


def _init_worker_s4(symwall_text: str) -> None:
    global _WORKER_FF_TIP3P, _WORKER_FF_GBN2, _WORKER_SYMWALL_LINES
    _, app, _ = _import_openmm()
    _WORKER_FF_TIP3P = app.ForceField("amber14-all.xml", "amber14/tip3p.xml")
    _WORKER_FF_GBN2 = app.ForceField("amber14-all.xml", "implicit/gbn2.xml")
    _WORKER_SYMWALL_LINES = [
        ln for ln in symwall_text.splitlines() if ln.startswith(("ATOM  ", "TER"))
    ]


def _get_first_conf_pos(res: gemmi.Residue, atom_name: str) -> gemmi.Position | None:
    for a in res.first_conformer():
        if a.name.strip() == atom_name:
            return a.pos
    return None


def build_symwall_6span_capped() -> tuple[str, dict[str, Any]]:
    """Build 6-span ACE/NME-capped 7H2O symmetry wall (Chains D..I, segid='SYMW')."""
    ref_st = gemmi.read_structure(str(RAW_7H2O_CIF))
    rec_7h2o = gemmi.read_structure(str(REC154_DIR / "7H2O.pdb"))

    # Verify raw 7H2O mmCIF is in exact receptors_154/7H2O.pdb coordinate frame
    frame_max_diff = 0.0
    n_frame_matched = 0
    for ch_id in ("A", "B"):
        for r_rec in rec_7h2o[0][ch_id]:
            r_raw = ref_st[0][ch_id][str(r_rec.seqid.num)][0]
            for a_rec in r_rec:
                p_raw = _get_first_conf_pos(r_raw, a_rec.name.strip())
                assert p_raw is not None
                frame_max_diff = max(frame_max_diff, float(a_rec.pos.dist(p_raw)))
                n_frame_matched += 1
    assert n_frame_matched == 1476 and frame_max_diff < 1e-4, (
        f"7H2O raw vs receptors_154 frame mismatch: {frame_max_diff:.6f} A"
    )

    cell = ref_st.cell
    op_ident = gemmi.Op("x,y,z")
    op_sym = gemmi.Op("-y,-x,-z+3/4")

    def xform(pos: gemmi.Position, op: gemmi.Op, shift: tuple[int, int, int]) -> np.ndarray:
        frac = cell.fractionalize(pos)
        ft = op.apply_to_xyz([frac.x, frac.y, frac.z])
        p = cell.orthogonalize(
            gemmi.Fractional(ft[0] + shift[0], ft[1] + shift[1], ft[2] + shift[2])
        )
        return np.array([p.x, p.y, p.z], dtype=np.float64)

    def get_res(src_ch: str, rnum: int) -> gemmi.Residue | None:
        rlist = ref_st[0][src_ch][str(rnum)]
        return rlist[0] if len(rlist) > 0 else None

    spans: list[tuple[str, str, int, int, gemmi.Op, tuple[int, int, int], dict[int, str]]] = [
        ("D", "B", 16, 19, op_ident, (1, 0, 0), {}),
        ("E", "B", 43, 44, op_ident, (1, 0, 0), {43: "ALA"}),
        ("F", "A", 66, 70, op_sym, (0, 0, -1), {66: "ALA"}),
        ("G", "B", 104, 110, op_sym, (0, 0, -1), {}),
        ("H", "B", 127, 130, op_sym, (0, 0, -1), {}),
        ("I", "B", 160, 160, op_sym, (0, 0, -1), {}),
    ]

    out_st = gemmi.Structure()
    model = gemmi.Model("1")
    for out_ch, src_ch, r_start, r_end, op, shift, muts in spans:
        ch = gemmi.Chain(out_ch)

        # N-terminal planar ACE cap (crystallographic flanking backbone if resolved, else planar)
        prev_r = get_res(src_ch, r_start - 1)
        r_ace = gemmi.Residue()
        r_ace.name = "ACE"
        r_ace.seqid = gemmi.SeqId(r_start - 1, " ")
        r_ace.entity_type = gemmi.EntityType.Polymer
        if prev_r is not None and all(
            _get_first_conf_pos(prev_r, k) is not None for k in ("CA", "C", "O")
        ):
            ace_pts = [
                ("CH3", "C", xform(_get_first_conf_pos(prev_r, "CA"), op, shift)),
                ("C", "C", xform(_get_first_conf_pos(prev_r, "C"), op, shift)),
                ("O", "O", xform(_get_first_conf_pos(prev_r, "O"), op, shift)),
            ]
        else:
            r0 = get_res(src_ch, r_start)
            assert r0 is not None
            p_n = xform(_get_first_conf_pos(r0, "N"), op, shift)
            p_ca = xform(_get_first_conf_pos(r0, "CA"), op, shift)
            p_c = xform(_get_first_conf_pos(r0, "C"), op, shift)
            c_ace = place_atom(p_c, p_ca, p_n, 1.329, 121.7, -120.0)
            o_ace = place_atom(p_ca, p_n, c_ace, 1.229, 122.9, 0.0)
            ch3_ace = place_atom(p_ca, p_n, c_ace, 1.522, 116.6, 180.0)
            ace_pts = [("CH3", "C", ch3_ace), ("C", "C", c_ace), ("O", "O", o_ace)]
        for aname, elem, pt in ace_pts:
            a = gemmi.Atom()
            a.name = aname
            a.element = gemmi.Element(elem)
            a.pos = gemmi.Position(float(pt[0]), float(pt[1]), float(pt[2]))
            a.occ = 1.0
            a.b_iso = 20.0
            r_ace.add_atom(a)
        ch.add_residue(r_ace)

        for rnum in range(r_start, r_end + 1):
            r = get_res(src_ch, rnum)
            assert r is not None
            mut = muts.get(rnum)
            nr = gemmi.Residue()
            nr.name = mut if mut else r.name
            nr.seqid = gemmi.SeqId(rnum, " ")
            nr.entity_type = gemmi.EntityType.Polymer
            seen: set[str] = set()
            for a in r.first_conformer():
                if a.is_hydrogen():
                    continue
                an = a.name.strip()
                if an in seen:
                    continue
                seen.add(an)
                if mut == "ALA" and an not in ("N", "CA", "C", "O", "CB"):
                    continue
                pt = xform(a.pos, op, shift)
                na = gemmi.Atom()
                na.name = an
                na.element = a.element
                na.pos = gemmi.Position(float(pt[0]), float(pt[1]), float(pt[2]))
                na.occ = 1.0
                na.b_iso = a.b_iso
                nr.add_atom(na)
            ch.add_residue(nr)

        # C-terminal planar NME cap
        next_r = get_res(src_ch, r_end + 1)
        r_nme = gemmi.Residue()
        r_nme.name = "NME"
        r_nme.seqid = gemmi.SeqId(r_end + 1, " ")
        r_nme.entity_type = gemmi.EntityType.Polymer
        if next_r is not None and all(
            _get_first_conf_pos(next_r, k) is not None for k in ("N", "CA")
        ):
            nme_pts = [
                ("N", "N", xform(_get_first_conf_pos(next_r, "N"), op, shift)),
                ("C", "C", xform(_get_first_conf_pos(next_r, "CA"), op, shift)),
            ]
        else:
            rl = get_res(src_ch, r_end)
            assert rl is not None
            l_ca = xform(_get_first_conf_pos(rl, "CA"), op, shift)
            l_c = xform(_get_first_conf_pos(rl, "C"), op, shift)
            l_o = xform(_get_first_conf_pos(rl, "O"), op, shift)
            p_nme_n = place_atom(l_o, l_ca, l_c, 1.329, 116.6, 180.0)
            p_nme_c = place_atom(l_ca, l_c, p_nme_n, 1.449, 121.7, 180.0)
            nme_pts = [("N", "N", p_nme_n), ("C", "C", p_nme_c)]
        for aname, elem, pt in nme_pts:
            a = gemmi.Atom()
            a.name = aname
            a.element = gemmi.Element(elem)
            a.pos = gemmi.Position(float(pt[0]), float(pt[1]), float(pt[2]))
            a.occ = 1.0
            a.b_iso = 20.0
            r_nme.add_atom(a)
        ch.add_residue(r_nme)
        model.add_chain(ch)

    out_st.add_model(model)
    symwall_text = format_trackb_pdb(
        out_st.make_pdb_string(),
        dict.fromkeys(("D", "E", "F", "G", "H", "I"), "SYMW"),
    )

    # Audit symmetry wall geometry against trimmed80, 154 native S1 ligands, and 154 ASU receptors
    wall_st = gemmi.read_pdb_string(symwall_text)
    wall_chains = [c.name for c in wall_st[0]]
    assert wall_chains == ["D", "E", "F", "G", "H", "I"], f"Unexpected chains: {wall_chains}"
    assert "C" not in wall_chains

    wall_pts: list[list[float]] = []
    wall_meta: list[str] = []
    for ch in wall_st[0]:
        for r in ch:
            for a in r:
                wall_pts.append([a.pos.x, a.pos.y, a.pos.z])
                wall_meta.append(f"{ch.name}:{r.name}{r.seqid.num}.{a.name}")
    wall_arr = np.array(wall_pts, dtype=np.float64)
    assert len(wall_arr) == 195, f"Expected 195 heavy atoms in 6-span symwall, got {len(wall_arr)}"

    # 1. Coverage error vs trimmed80
    w80 = gemmi.read_structure(str(TRIMMED80_PDB))
    max_t80_err = 0.0
    n_t80 = 0
    for ch in w80[0]:
        for r in ch:
            for a in r:
                pt = np.array([a.pos.x, a.pos.y, a.pos.z], dtype=np.float64)
                max_t80_err = max(max_t80_err, float(np.min(np.linalg.norm(wall_arr - pt, axis=1))))
                n_t80 += 1
    assert n_t80 == 80

    # 2. Min dist to all 154 P4322 aligned S1 native ligands
    cat = json.loads(CATALOG_JSON.read_text())
    p4322_ids = {p.stem for p in REC154_DIR.glob("*.pdb")}
    min_lig_d = 999.0
    min_lig_info = ""
    n_lig = 0
    for ent in cat["entries"]:
        if ent["pdb_id"] not in p4322_ids:
            continue
        sdf = ALIGNED_LIG_DIR / f"{ent['entry_id']}.sdf"
        mol = Chem.MolFromMolFile(str(sdf), removeHs=True)
        if mol is None:
            mol = Chem.MolFromMolFile(str(sdf), sanitize=False, removeHs=True)
        assert mol is not None
        conf = mol.GetConformer()
        lpts = np.array(
            [list(conf.GetAtomPosition(i)) for i in range(mol.GetNumAtoms())],
            dtype=np.float64,
        )
        dmat = np.linalg.norm(lpts[:, None, :] - wall_arr[None, :, :], axis=2)
        idx = np.unravel_index(int(np.argmin(dmat)), dmat.shape)
        md = float(dmat[idx])
        n_lig += 1
        if md < min_lig_d:
            min_lig_d = md
            min_lig_info = f"{ent['entry_id']}->{wall_meta[idx[1]]}"

    # 3. Min dist to all 154 receptors_154 ASU heavy atoms
    min_asu_d = 999.0
    min_asu_info = ""
    for p in sorted(REC154_DIR.glob("*.pdb")):
        rst = gemmi.read_structure(str(p))
        rpts: list[list[float]] = []
        rmeta: list[str] = []
        for ch in rst[0]:
            for r in ch:
                for a in r:
                    rpts.append([a.pos.x, a.pos.y, a.pos.z])
                    rmeta.append(f"{ch.name}:{r.name}{r.seqid.num}.{a.name}")
        rarr = np.array(rpts, dtype=np.float64)
        dmat = np.linalg.norm(rarr[:, None, :] - wall_arr[None, :, :], axis=2)
        idx = np.unravel_index(int(np.argmin(dmat)), dmat.shape)
        md = float(dmat[idx])
        if md < min_asu_d:
            min_asu_d = md
            min_asu_info = f"{p.stem}:{rmeta[idx[0]]}->{wall_meta[idx[1]]}"

    # 4. RDKit + OpenMM compile check on standalone symwall
    rd_sym = Chem.MolFromPDBBlock(symwall_text, sanitize=True, removeHs=True)
    assert rd_sym is not None, "Standalone 6-span symwall failed RDKit sanitize"

    assert max_t80_err <= 0.001, f"max_trimmed80_coverage_err={max_t80_err:.6f} > 0.001 A"
    assert min_lig_d >= 2.20, f"min_symwall_to_native_lig={min_lig_d:.4f} < 2.20 A"
    assert min_asu_d >= 2.00, f"min_symwall_to_asu_heavy={min_asu_d:.4f} < 2.00 A"

    SYMWALL_PDB.write_text(symwall_text)
    stats = {
        "n_chains": len(wall_chains),
        "chains": wall_chains,
        "n_residues": sum(len(c) for c in wall_st[0]),
        "n_heavy_atoms": len(wall_arr),
        "max_trimmed80_coverage_err_A": round(max_t80_err, 6),
        "n_p4322_ligands_checked": n_lig,
        "min_symwall_to_native_lig_A": round(min_lig_d, 4),
        "min_symwall_to_native_lig_pair": min_lig_info,
        "min_symwall_to_asu_heavy_A": round(min_asu_d, 4),
        "min_symwall_to_asu_heavy_pair": min_asu_info,
    }
    return symwall_text, stats


def strip_soak_to_tracka(soak_pdb_text: str) -> tuple[str, dict[str, int]]:
    """Round-trip strip Track-B soak PDB -> immutable Track-A export format (A/B heavy, 2 TERs)."""
    st = gemmi.read_pdb_string(soak_pdb_text)
    out_st = gemmi.Structure()
    out_model = gemmi.Model("1")
    for ch_id in ("A", "B"):
        src_ch = st[0].find_chain(ch_id)
        assert src_ch is not None
        new_ch = gemmi.Chain(ch_id)
        for r in src_ch:
            if r.name.strip() in ("ACE", "NME", "HOH"):
                continue
            if not gemmi.find_tabulated_residue(r.name).is_amino_acid():
                continue
            nr = gemmi.Residue()
            nr.name = r.name
            nr.seqid = r.seqid
            nr.entity_type = gemmi.EntityType.Polymer
            for a in r:
                if a.is_hydrogen():
                    continue
                na = a.clone()
                na.altloc = "\x00"
                na.occ = 1.0
                nr.add_atom(na)
            new_ch.add_residue(nr)
        out_model.add_chain(new_ch)
    out_st.add_model(out_model)
    out_st.add_entity_types()

    lines = [ln for ln in out_st.make_pdb_string().splitlines() if ln.startswith(("ATOM  ", "TER"))]
    n_ter = sum(1 for ln in lines if ln.startswith("TER"))
    n_heavy = sum(1 for ln in lines if ln.startswith("ATOM  "))
    n_bad = sum(
        1
        for ln in lines
        if ln.startswith("ATOM  ")
        and (
            ln[76:78].strip() == "H"
            or ln[17:20].strip() in ("ACE", "NME", "HOH")
            or ln[21] not in ("A", "B")
        )
    )
    return "\n".join(lines) + "\nEND\n", {
        "n_heavy_atoms": n_heavy,
        "n_bad_atoms": n_bad,
        "n_ter": n_ter,
    }


def process_single_receptor_s4(
    task: tuple[str, list[tuple[int, float, float, float]]],
    *,
    his51_state: str = "hid",
    prot_dir: Path | None = None,
    soak_dir: Path | None = None,
    symwall_lines: list[str] | None = None,
) -> dict[str, Any]:
    """Worker: merge Track-B A/B + symwall D..I + Tier-1 W, jointly H-minimize, verify all gates."""
    mm, app, unit = _import_openmm()
    his51_variant, _ = resolve_his51_variant(his51_state)
    pdb_id, tier1_waters = task
    prot_path = (prot_dir if prot_dir is not None else PROT_DIR) / f"{pdb_id}.pdb"
    rec154_path = REC154_DIR / f"{pdb_id}.pdb"
    target_soak_dir = soak_dir if soak_dir is not None else SOAK_DIR
    target_soak_dir.mkdir(parents=True, exist_ok=True)
    out_path = target_soak_dir / f"{pdb_id}.pdb"

    ff_tip3p = _WORKER_FF_TIP3P or app.ForceField("amber14-all.xml", "amber14/tip3p.xml")
    ff_gbn2 = _WORKER_FF_GBN2 or app.ForceField("amber14-all.xml", "implicit/gbn2.xml")

    active_symwall = (
        symwall_lines
        if symwall_lines is not None
        else (
            _WORKER_SYMWALL_LINES
            if _WORKER_SYMWALL_LINES
            else [
                ln
                for ln in SYMWALL_PDB.read_text().splitlines()
                if ln.startswith(("ATOM  ", "TER"))
            ]
        )
    )

    # Assemble input PDB: Track-B Chains A, B (heavy+H from S3) + heavy Chains D..I + heavy Chain W
    ab_lines = [ln for ln in prot_path.read_text().splitlines() if ln.startswith(("ATOM  ", "TER"))]
    water_lines: list[str] = []
    ser = 90000
    for w_seq, wx, wy, wz in tier1_waters:
        ser += 1
        water_lines.append(
            f"HETATM{ser:5d}  O   HOH W{w_seq:4d}    {wx:8.3f}{wy:8.3f}{wz:8.3f}"
            f"  1.00 20.00      SWAT O  "
        )
    water_lines.append("TER")

    merged_text = "\n".join(ab_lines + active_symwall + water_lines + ["END"]) + "\n"

    pdb_in = app.PDBFile(io.StringIO(merged_text))
    mod = app.Modeller(pdb_in.topology, pdb_in.positions)

    # Explicit protonation variants (preserving HIS51/HIP47/ASP/CYS on A/B; pH 4.8 on D..I & W)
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

    mod.addHydrogens(ff_tip3p, pH=4.8, variants=variants)
    restored_nm, _ = openmm_holonomic_h_minimize(
        mod.topology, mod.positions, ff_tip3p, max_iterations=300, threads="1"
    )

    buf = io.StringIO()
    app.PDBFile.writeFile(mod.topology, restored_nm * unit.nanometer, buf, keepIds=True)
    out_pdb_text = format_trackb_pdb(buf.getvalue(), SEGID_MAP_SOAK)
    out_path.write_text(out_pdb_text)

    # Reload-verify ALL Gate S4 invariants from written file on disk
    reloaded_text = out_path.read_text()
    reloaded_st = gemmi.read_pdb_string(reloaded_text)
    chains = [c.name for c in reloaded_st[0]]
    assert chains == ["A", "B", "D", "E", "F", "G", "H", "I", "W"], f"{pdb_id}: chains={chains}"
    assert "C" not in chains

    # 1. OpenMM amber14+tip3p clean compile + exact charges + H bond lengths
    pdb_re = app.PDBFile(io.StringIO(reloaded_text))
    sys_tip3p = ff_tip3p.createSystem(
        pdb_re.topology,
        nonbondedMethod=app.NoCutoff,
        constraints=app.HBonds,
        rigidWater=False,
    )
    nb = next(f for f in sys_tip3p.getForces() if isinstance(f, mm.NonbondedForce))
    res_q: dict[tuple[str, int, str], float] = {}
    for atom in pdb_re.topology.atoms():
        q = nb.getParticleParameters(atom.index)[0].value_in_unit(unit.elementary_charge)
        key = (atom.residue.chain.id, int(atom.residue.id), atom.residue.name)
        res_q[key] = res_q.get(key, 0.0) + q

    pos_re_A = np.array(
        [[p.x, p.y, p.z] for p in pdb_re.positions.value_in_unit(unit.angstrom)],
        dtype=np.float64,
    )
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

    # 2. OpenMM amber14+gbn2 clean compile with Chain W stripped (Chains A, B, D..I retained)
    dry_lines = [
        ln
        for ln in reloaded_text.splitlines()
        if not (ln.startswith(("ATOM  ", "HETATM", "TER")) and len(ln) > 21 and ln[21] == "W")
        and not ln.startswith("CONECT")
    ]
    pdb_dry = app.PDBFile(io.StringIO("\n".join(dry_lines) + "\n"))
    _ = ff_gbn2.createSystem(pdb_dry.topology, nonbondedMethod=app.NoCutoff)

    # 3. Round-trip Track-A export stripping + 0.00e+00 A drift vs immutable receptors_154/<PDB>.pdb
    stripped_text, strip_stats = strip_soak_to_tracka(reloaded_text)
    st_strip = gemmi.read_pdb_string(stripped_text)
    st_ref = gemmi.read_structure(str(rec154_path))

    ref_map: dict[tuple[str, int, str, str], np.ndarray] = {}
    for ch in st_ref[0]:
        for r in ch:
            for a in r:
                ref_map[(ch.name, r.seqid.num, r.name.strip(), a.name.strip())] = np.array(
                    [a.pos.x, a.pos.y, a.pos.z], dtype=np.float64
                )

    max_drift = 0.0
    matched = 0
    for ch in st_strip[0]:
        for r in ch:
            for a in r:
                key = (ch.name, r.seqid.num, r.name.strip(), a.name.strip())
                drift = float(
                    np.linalg.norm(
                        np.array([a.pos.x, a.pos.y, a.pos.z], dtype=np.float64) - ref_map[key]
                    )
                )
                max_drift = max(max_drift, drift)
                matched += 1

    # Verify exact Tier-1 water oxygen coordinates preserved (exact at %.3f PDB precision)
    w_ch = reloaded_st[0]["W"]
    assert len(w_ch) == 5, f"{pdb_id}: expected 5 Tier-1 waters on Chain W, got {len(w_ch)}"
    max_water_o_drift = 0.0
    for w_seq, wx, wy, wz in tier1_waters:
        w_res = w_ch[str(w_seq)][0]
        o_pos = w_res["O"][0].pos
        # Compare against %.3f rounded target
        ref_w = np.array([round(wx, 3), round(wy, 3), round(wz, 3)], dtype=np.float64)
        cur_w = np.array([o_pos.x, o_pos.y, o_pos.z], dtype=np.float64)
        max_water_o_drift = max(max_water_o_drift, float(np.linalg.norm(cur_w - ref_w)))

    count_oxt = sum(
        1
        for ln in reloaded_text.splitlines()
        if ln.startswith(("ATOM  ", "HETATM")) and ln[12:16].strip() == "OXT"
    )

    return {
        "pdb_id": pdb_id,
        "his51_state": his51_state.strip().lower(),
        "chains": chains,
        "n_atoms": pdb_re.topology.getNumAtoms(),
        "count_oxt": count_oxt,
        "q_his51": round(res_q[("B", 51, "HIS")], 6),
        "q_his47": round(res_q[("B", 47, "HIS")], 6),
        "q_glu88": round(res_q[("A", 88, "GLU")], 6),
        "max_oh_nh_A": round(max_oh_nh, 6),
        "max_sh_A": round(max_sh, 6),
        "max_water_o_drift_A": round(max_water_o_drift, 6),
        "tracka_heavy_atoms": strip_stats["n_heavy_atoms"],
        "tracka_bad_atoms": strip_stats["n_bad_atoms"],
        "tracka_ter": strip_stats["n_ter"],
        "tracka_matched": matched,
        "tracka_max_drift_A": max_drift,
        "tip3p_ok": True,
        "gbn2_dry_ok": True,
    }


def main(argv: Sequence[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    his51_variant, expected_q_his51 = resolve_his51_variant(args.his51_state)
    t0 = time.time()
    assert WATER_MANIFEST_JSON.exists(), f"Missing {WATER_MANIFEST_JSON}"
    prot_files = sorted(PROT_DIR.glob("*.pdb"))
    assert len(prot_files) == 154, f"Expected 154 receptors_prot_ph48/*.pdb, got {len(prot_files)}"

    # 1. Build and verify 6-span ACE/NME-capped symmetry wall (Chains D..I)
    print("[Local S4] Building 6-span ACE/NME-capped 7H2O symmetry wall...", flush=True)
    symwall_text, sym_stats = build_symwall_6span_capped()
    print(f"[Local S4]   symwall: {json.dumps(sym_stats)}", flush=True)

    # 2. Load Tier-1 waters (W01-W04, W07) from water_manifest_154.json
    manifest = json.loads(WATER_MANIFEST_JSON.read_text())
    receptors_map = manifest["receptors"]
    assert len(receptors_map) == 154

    tasks: list[tuple[str, list[tuple[int, float, float, float]]]] = []
    for p in prot_files:
        pdb_id = p.stem
        rec_entry = receptors_map[pdb_id]
        waters = rec_entry["waters"]
        t1_list: list[tuple[int, float, float, float]] = []
        for wid, w_seq in TIER1_WATER_ORDER:
            w = waters[wid]
            assert w["tier"] == 1 and w["status"] == "ACTIVE"
            x, y, z = w["xyz"]
            t1_list.append((w_seq, float(x), float(y), float(z)))
        tasks.append((pdb_id, t1_list))

    # 3. Assemble and jointly H-minimize all 154/154 receptors_soak_ph48/<PDB>.pdb in parallel
    SOAK_DIR.mkdir(parents=True, exist_ok=True)
    n_workers = min(16, max(1, os.cpu_count() or 12))
    print(
        f"[Local S4] Building 154 composite soak assemblies (B:HIS51={his51_variant}) "
        f"across {n_workers} CPU workers...",
        flush=True,
    )
    results: list[dict[str, Any]] = []
    mp_ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=n_workers,
        mp_context=mp_ctx,
        initializer=_init_worker_s4,
        initargs=(symwall_text,),
    ) as pool:
        futs = [
            pool.submit(process_single_receptor_s4, t, his51_state=args.his51_state) for t in tasks
        ]
        for done_i, fut in enumerate(as_completed(futs), 1):
            results.append(fut.result())
            if done_i % 30 == 0 or done_i == len(tasks):
                print(
                    f"[Local S4]   completed {done_i}/{len(tasks)} ({time.time() - t0:.1f}s)",
                    flush=True,
                )
    results.sort(key=lambda r: r["pdb_id"])

    # 4. Enforce ALL Gate S4 invariants
    soak_files = sorted(SOAK_DIR.glob("*.pdb"))
    assert len(soak_files) == 154, f"Expected 154 soak files, got {len(soak_files)}"
    assert all("C" not in r["chains"] for r in results), "Chain C found in soak PDB!"
    assert all(r["count_oxt"] == 0 for r in results)
    assert all(
        abs(r["q_his51"] - expected_q_his51) < 1e-4
        and abs(r["q_his47"] - 1.0) < 1e-4
        and abs(r["q_glu88"] - (-1.0)) < 1e-4
        for r in results
    )
    global_max_oh_nh = max(r["max_oh_nh_A"] for r in results)
    global_max_sh = max(r["max_sh_A"] for r in results)
    global_max_water_drift = max(r["max_water_o_drift_A"] for r in results)
    global_max_tracka_drift = max(r["tracka_max_drift_A"] for r in results)

    assert global_max_oh_nh <= 1.02, f"soak max_OH_NH={global_max_oh_nh} > 1.02 A"
    assert global_max_sh <= 1.35, f"soak max_SH={global_max_sh} > 1.35 A"
    assert global_max_water_drift == 0.0, f"water O drift={global_max_water_drift}"
    assert all(
        r["tracka_heavy_atoms"] == 1476
        and r["tracka_bad_atoms"] == 0
        and r["tracka_ter"] == 2
        and r["tracka_matched"] == 1476
        for r in results
    )
    assert global_max_tracka_drift == 0.0, f"Track-A drift={global_max_tracka_drift}"
    assert all(r["tip3p_ok"] and r["gbn2_dry_ok"] for r in results)

    dt = time.time() - t0
    print(f"[ASSERT Gate S4] PASS in {dt:.1f}s:")
    print(
        f"  p4322_symwall_6span_capped.pdb: {sym_stats['n_residues']} res, "
        f"{sym_stats['n_heavy_atoms']} heavy atoms, chains={sym_stats['chains']}"
    )
    print(
        f"  symwall audit: trimmed80_err={sym_stats['max_trimmed80_coverage_err_A']:.6f} A "
        f"(<=0.001), min_lig={sym_stats['min_symwall_to_native_lig_A']:.4f} A (>=2.20, "
        f"{sym_stats['min_symwall_to_native_lig_pair']}), "
        f"min_asu={sym_stats['min_symwall_to_asu_heavy_A']:.4f} A (>=2.00, "
        f"{sym_stats['min_symwall_to_asu_heavy_pair']})"
    )
    print(
        f"  receptors_soak_ph48: {len(soak_files)}/154, B:HIS51={expected_q_his51:+.1f} "
        f"({his51_variant}), Chain C absent in 154/154, OpenMM tip3p=154/154 & gbn2(dry)=154/154"
    )
    print(
        f"  soak H-geom: max_OH_NH={global_max_oh_nh:.6f} A (<=1.02), "
        f"max_SH={global_max_sh:.6f} A (<=1.35), max_water_O_drift={global_max_water_drift:.6e} A"
    )
    print(
        f"  round-trip Track-A strip: 154/154 exact 1476 heavy atoms, 0 H/cap/sym/HOH, "
        f"2 TERs, max_drift={global_max_tracka_drift:.6e} A"
    )


if __name__ == "__main__":
    main()
