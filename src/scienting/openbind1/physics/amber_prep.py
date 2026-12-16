# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""AmberTools pH 4.8 (HIP51) receptor protonation, prmtop parsing, and dual-Tyr161 audit."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import gemmi
import numpy as np
from numpy.typing import NDArray

from scienting.openbind1.physics.pocket_pca import (
    check_full_protein_bond_integrity,
    count_receptor_heavy_atoms,
    measure_tyr161_rotamer,
)
from scienting.openbind1.physics.types import (
    AMBER_AA_NAMES,
    AMBER_PRMTOP_CHARGE_SCALE,
    BONDI_RADII_BY_Z,
    OBC2_SCREEN_BY_Z,
    TYR161_MAJOR_PDB_ID,
    TYR161_MAJOR_PRIOR_KCAL,
    TYR161_MINOR_PDB_ID,
    TYR161_MINOR_PRIOR_KCAL,
    AmberPrmtopData,
    DualTyr161Ensemble,
    PocketCutout,
    ReceptorMicrostate,
    ReceptorPrepError,
)
from scienting.openbind1.scoring import _is_aa, _std_aa_name


def resolve_tleap_bin(explicit_bin: Path | None = None) -> Path:
    """Locate AmberTools ``tleap`` binary in explicit path, pixi physics env, or PATH."""
    candidates: list[Path] = []
    if explicit_bin is not None:
        candidates.append(explicit_bin)
    env_bin = os.environ.get("OPENBIND_TLEAP_BIN")
    if env_bin:
        candidates.append(Path(env_bin))
    candidates.append(Path(".pixi/envs/physics/bin/tleap"))
    exe_parents = Path(sys.executable).resolve().parents
    if len(exe_parents) >= 3:
        candidates.append(exe_parents[2] / "physics" / "bin" / "tleap")
    found = shutil.which("tleap")
    if found:
        candidates.append(Path(found))
    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand.resolve()
    msg = "AmberTools `tleap` binary not found; install/activate pixi `physics` environment."
    raise ReceptorPrepError(msg)


def _parse_prmtop_float_block(txt: str, flag: str) -> NDArray[np.float64] | None:
    pattern = rf"%FLAG\s+{re.escape(flag)}\s*\n%FORMAT[^\n]*\n(.*?)(?=\n%FLAG|\Z)"
    m = re.search(pattern, txt, re.S)
    if not m:
        return None
    return np.array([float(tok) for tok in m.group(1).split()], dtype=np.float64)


def _parse_prmtop_int_block(txt: str, flag: str) -> list[int] | None:
    pattern = rf"%FLAG\s+{re.escape(flag)}\s*\n%FORMAT[^\n]*\n(.*?)(?=\n%FLAG|\Z)"
    m = re.search(pattern, txt, re.S)
    if not m:
        return None
    return [int(tok) for tok in m.group(1).split()]


def _parse_prmtop_atom_names(txt: str) -> list[str]:
    pattern = r"%FLAG\s+ATOM_NAME\s*\n%FORMAT[^\n]*\n(.*?)(?=\n%FLAG|\Z)"
    m = re.search(pattern, txt, re.S)
    if not m:
        return []
    names: list[str] = []
    for ln in m.group(1).splitlines():
        for i in range(0, len(ln), 4):
            tok = ln[i : i + 4].strip()
            if tok:
                names.append(tok)
    return names


def load_amber_prmtop_parameters(amber_pdb: Path, prmtop_path: Path) -> AmberPrmtopData:
    """Parse and verify 1-to-1 Amber ff14SB charges, radii, and GB screening factors."""
    txt = prmtop_path.read_text(encoding="utf-8")
    q_raw = _parse_prmtop_float_block(txt, "CHARGE")
    if q_raw is None:
        msg = f"Missing %FLAG CHARGE in {prmtop_path}"
        raise ReceptorPrepError(msg)
    charges_e = q_raw / AMBER_PRMTOP_CHARGE_SCALE
    atom_names = _parse_prmtop_atom_names(txt)
    z_list = _parse_prmtop_int_block(txt, "ATOMIC_NUMBER")
    radii = _parse_prmtop_float_block(txt, "RADII")
    screens = _parse_prmtop_float_block(txt, "SCREEN")

    st_amb = gemmi.read_structure(str(amber_pdb))
    pdb_atoms = [a for ch in st_amb[0] for r in ch for a in r]
    if len(charges_e) != len(pdb_atoms):
        msg = (
            f"Atom count mismatch: prmtop={len(charges_e)} vs pdb={len(pdb_atoms)} ({prmtop_path})"
        )
        raise ReceptorPrepError(msg)
    if not atom_names or len(atom_names) != len(pdb_atoms):
        atom_names = [a.name.strip() for a in pdb_atoms]
    if z_list is None or len(z_list) != len(pdb_atoms):
        z_list = [int(a.element.atomic_number) for a in pdb_atoms]
    if radii is None or len(radii) != len(pdb_atoms):
        radii = np.array([BONDI_RADII_BY_Z.get(z, 1.70) for z in z_list], dtype=np.float64)
    if screens is None or len(screens) != len(pdb_atoms):
        screens = np.array([OBC2_SCREEN_BY_Z.get(z, 0.80) for z in z_list], dtype=np.float64)

    return AmberPrmtopData(
        prmtop_path=prmtop_path,
        atom_names=tuple(atom_names),
        atomic_numbers=tuple(z_list),
        charges_e=charges_e,
        radii_ang=radii,
        screens=screens,
        total_charge_e=float(np.sum(charges_e)),
    )


def _write_tleap_input_pdb(
    st_clean: gemmi.Structure,
    tleap_in_pdb: Path,
    *,
    pdb_id: str,
) -> dict[int, tuple[str, int, str]]:
    """Serialize pH 4.8 polymer residues (preserving HIP/HIE/HID as ATOM) for ``tleap``."""
    res_map: dict[int, tuple[str, int, str]] = {}
    out_st = gemmi.Structure()
    model = gemmi.Model(1)
    amber_seq = 0
    for ch_id in ("A", "B"):
        src_ch = st_clean[0].find_chain(ch_id)
        if src_ch is None:
            continue
        new_ch = gemmi.Chain(ch_id)
        for res in src_ch:
            if not _is_aa(res) or res.seqid.num is None:
                continue
            amber_seq += 1
            rnum = int(res.seqid.num)
            std_name = _std_aa_name(res.name)
            amber_name = "HIP" if (ch_id == "B" and rnum == 51 and std_name == "HIS") else std_name
            if amber_name == "HIS":
                amber_name = "HIP" if (ch_id == "B" and rnum == 47) else "HIE"
            res_map[amber_seq] = (ch_id, rnum, amber_name)
            nr = gemmi.Residue()
            nr.name = amber_name
            nr.seqid = gemmi.SeqId(rnum, " ")
            nr.entity_type = gemmi.EntityType.Polymer
            for atom in res.first_conformer():
                if atom.is_hydrogen() or atom.name.strip() == "OXT":
                    continue
                na = atom.clone()
                na.altloc = "\x00"
                na.occ = 1.0
                nr.add_atom(na)
            new_ch.add_residue(nr)
        model.add_chain(new_ch)
    out_st.add_model(model)
    # Do NOT call out_st.add_entity_types(): gemmi marks Amber names like HIP as NonPolymer
    # (HETATM), which previously dropped B:HIP47 and catalytic B:HIP51 before tleap!
    clean_lines: list[str] = []
    for ln in out_st.make_pdb_string().splitlines():
        if ln.startswith("HETATM") and ln[17:20].strip().upper() in AMBER_AA_NAMES:
            ln = "ATOM  " + ln[6:]
        if ln.startswith(("ATOM  ", "TER", "END")):
            clean_lines.append(ln)
    pdb_text = "\n".join(clean_lines) + "\n"
    tleap_in_pdb.write_text(pdb_text, encoding="utf-8")

    st_written = gemmi.read_pdb_string(pdb_text)
    written_res = [
        (ch.name, int(r.seqid.num or -1), r.name.strip().upper())
        for ch in st_written[0]
        for r in ch
    ]
    expected_res = [res_map[k] for k in range(1, len(res_map) + 1)]
    if len(written_res) != len(res_map) or written_res != expected_res:
        msg = (
            f"tleap input residue mismatch for {pdb_id}: wrote {len(written_res)} "
            f"vs res_map={len(res_map)}"
        )
        raise ReceptorPrepError(msg)
    if ("B", 51, "HIP") in expected_res and ("B", 51, "HIP") not in written_res:
        msg = f"Catalytic B:HIP51 missing from {tleap_in_pdb}"
        raise ReceptorPrepError(msg)
    return res_map


def prepare_receptor_amber_ph48(
    pdb_id: str,
    clean_pdb: Path,
    out_dir: Path,
    *,
    tleap_bin: Path | None = None,
) -> ReceptorMicrostate:
    """Protonate a clean heavy-atom receptor at pH 4.8 (HIP51) via AmberTools ``tleap``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tleap = resolve_tleap_bin(tleap_bin)

    st_clean = gemmi.read_structure(str(clean_pdb))
    st_clean.setup_entities()
    st_clean.remove_alternative_conformations()
    ok_bonds, viols = check_full_protein_bond_integrity(st_clean)
    if not ok_bonds:
        msg = f"Receptor {pdb_id} failed bond integrity before tleap: {viols[:5]}"
        raise ReceptorPrepError(msg)

    tleap_in_pdb = out_dir / f"{pdb_id}_tleap_in.pdb"
    res_map = _write_tleap_input_pdb(st_clean, tleap_in_pdb, pdb_id=pdb_id)

    amber_pdb = out_dir / f"{pdb_id}_pH48_amber.pdb"
    prmtop_p = out_dir / f"{pdb_id}_pH48.prmtop"
    inpcrd_p = out_dir / f"{pdb_id}_pH48.inpcrd"
    leap_in = out_dir / f"{pdb_id}_tleap.in"
    leap_in.write_text(
        "\n".join(
            [
                "source leaprc.protein.ff14SB",
                "set default PBradii mbondi3",
                f"mol = loadpdb {tleap_in_pdb.name}",
                f"saveamberparm mol {prmtop_p.name} {inpcrd_p.name}",
                f"savepdb mol {amber_pdb.name}",
                "quit",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    proc = subprocess.run(
        [str(tleap), "-f", leap_in.name],
        cwd=out_dir,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    if proc.returncode != 0 or not amber_pdb.is_file() or not prmtop_p.is_file():
        msg = f"tleap failed for {pdb_id} (rc={proc.returncode}): {proc.stderr[-500:]}"
        raise ReceptorPrepError(msg)

    st_amb_check = gemmi.read_structure(str(amber_pdb))
    amb_res_names = [r.name.strip().upper() for ch in st_amb_check[0] for r in ch]
    exp_res_names = [res_map[k][2] for k in range(1, len(res_map) + 1)]
    if len(amb_res_names) != len(res_map) or amb_res_names != exp_res_names:
        msg = (
            f"Post-tleap residue mismatch for {pdb_id}: amber={len(amb_res_names)} "
            f"vs res_map={len(res_map)}"
        )
        raise ReceptorPrepError(msg)

    res_map_path = out_dir / "amber_res_map.json"
    res_map_path.write_text(
        json.dumps({str(k): list(v) for k, v in res_map.items()}, indent=2) + "\n",
        encoding="utf-8",
    )
    prmtop_data = load_amber_prmtop_parameters(amber_pdb, prmtop_p)
    found_y, chi1, rot_label = measure_tyr161_rotamer(st_clean)
    if not found_y:
        msg = f"Could not measure Tyr161 chi1 on {pdb_id}"
        raise ReceptorPrepError(msg)

    prior = TYR161_MINOR_PRIOR_KCAL if rot_label == "minor" else TYR161_MAJOR_PRIOR_KCAL
    return ReceptorMicrostate(
        pdb_id=pdb_id,
        state_key=rot_label,
        rotamer_label=rot_label,
        tyr161_chi1_deg=chi1,
        dg_rec0_prior_kcal=prior,
        clean_pdb_path=clean_pdb,
        amber_pdb_path=amber_pdb,
        prmtop_path=prmtop_p,
        amber_res_map=res_map,
        n_clean_heavy_atoms=count_receptor_heavy_atoms(st_clean),
        n_amber_all_atoms=len(prmtop_data.atomic_numbers),
        prmtop_data=prmtop_data,
    )


def verify_dual_tyr161_ensemble(
    microstates: dict[str, ReceptorMicrostate],
) -> DualTyr161Ensemble:
    """Verify iso-stoichiometric 7H1T (major) and 7I9N (minor) microstate pair."""
    if TYR161_MAJOR_PDB_ID not in microstates or TYR161_MINOR_PDB_ID not in microstates:
        msg = (
            f"Dual Tyr161 ensemble requires both {TYR161_MAJOR_PDB_ID} and "
            f"{TYR161_MINOR_PDB_ID}; found {sorted(microstates)}"
        )
        raise ReceptorPrepError(msg)
    major = microstates[TYR161_MAJOR_PDB_ID]
    minor = microstates[TYR161_MINOR_PDB_ID]
    if major.n_clean_heavy_atoms != minor.n_clean_heavy_atoms:
        msg = (
            f"Clean heavy-atom mismatch: {major.n_clean_heavy_atoms} vs {minor.n_clean_heavy_atoms}"
        )
        raise ReceptorPrepError(msg)
    if major.n_amber_all_atoms != minor.n_amber_all_atoms:
        msg = f"Amber all-atom mismatch: {major.n_amber_all_atoms} vs {minor.n_amber_all_atoms}"
        raise ReceptorPrepError(msg)
    if abs(major.prmtop_data.total_charge_e - minor.prmtop_data.total_charge_e) > 1e-3:
        msg = (
            f"Charge mismatch: {major.prmtop_data.total_charge_e:.4f} vs "
            f"{minor.prmtop_data.total_charge_e:.4f}"
        )
        raise ReceptorPrepError(msg)
    return DualTyr161Ensemble(major=major, minor=minor)


def apply_relaxed_pocket_sidechains(
    ms: ReceptorMicrostate,
    pocket: PocketCutout,
    pocket_coords_star_ang: NDArray[np.float64],
) -> gemmi.Structure:
    """Apply relaxed first-shell sidechain heavy-atom coords ``P*`` onto clean receptor."""
    clean_st = ms.read_clean_structure()
    if not pocket.tethered_sidechain_heavy_1idx or not pocket.cutout_to_full_amber_idx:
        return clean_st
    amb_meta: dict[int, tuple[str, int, str]] = {}
    aseq, g_i = 0, 0
    for ch in gemmi.read_structure(str(ms.amber_pdb_path))[0]:
        for res in ch:
            aseq += 1
            meta = ms.amber_res_map.get(aseq)
            cid, rnum = (meta[0], meta[1]) if meta else (ch.name or "A", int(res.seqid.num or aseq))
            for atom in res:
                amb_meta[g_i] = (cid, rnum, atom.name.strip())
                g_i += 1
    updates: dict[tuple[str, int, str], NDArray[np.float64]] = {}
    for c_1idx in pocket.tethered_sidechain_heavy_1idx:
        g_idx = pocket.cutout_to_full_amber_idx.get(int(c_1idx) - 1)
        if g_idx is not None and g_idx in amb_meta:
            updates[amb_meta[g_idx]] = pocket_coords_star_ang[int(c_1idx) - 1]
    if not updates:
        return clean_st
    updated_st = clean_st.clone()
    for ch in updated_st[0]:
        for res in ch:
            if res.seqid.num is None:
                continue
            rnum = int(res.seqid.num)
            for atom in res:
                pt = updates.get((ch.name, rnum, atom.name.strip()))
                if pt is not None:
                    atom.pos = gemmi.Position(float(pt[0]), float(pt[1]), float(pt[2]))
    ok_bonds, _ = check_full_protein_bond_integrity(updated_st)
    return updated_st if ok_bonds else clean_st
