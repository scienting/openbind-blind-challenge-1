# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Canonical 3-chain PDB serialization and deterministic ZIP archiving."""

from __future__ import annotations

import csv
import hashlib
import zipfile
from pathlib import Path

import gemmi
from rdkit import Chem

from scienting.openbind1.physics.types import Track1PhysicsError
from scienting.openbind1.scoring import _is_aa

ZIP_FIXED_DT: tuple[int, int, int, int, int, int] = (2026, 1, 1, 0, 0, 0)


def write_canonical_complex_pdb(
    rec_st: gemmi.Structure,
    lig_mol: Chem.Mol,
    out_pdb: Path,
) -> None:
    """Serialize 0-H %.3f 3-chain PDB (A/B + exact 2 TERs + C:LIG with flavor=4 CONECT)."""
    clean_st = gemmi.Structure()
    model = gemmi.Model(1)
    for ch_id in ("A", "B"):
        src_ch = rec_st[0].find_chain(ch_id)
        if src_ch is None:
            continue
        new_ch = gemmi.Chain(ch_id)
        for res in src_ch:
            if not _is_aa(res):
                continue
            nr = gemmi.Residue()
            nr.name = res.name
            nr.seqid = res.seqid
            nr.entity_type = gemmi.EntityType.Polymer
            seen: set[str] = set()
            for a in res.first_conformer():
                an = a.name.strip()
                if a.is_hydrogen() or an == "OXT" or an in seen:
                    continue
                seen.add(an)
                na = a.clone()
                na.altloc = "\x00"
                na.occ = 1.0
                nr.add_atom(na)
            new_ch.add_residue(nr)
        model.add_chain(new_ch)
    clean_st.add_model(model)
    clean_st.add_entity_types()
    rec_lines = [
        ln for ln in clean_st.make_pdb_string().splitlines() if ln.startswith(("ATOM  ", "TER"))
    ]

    m = Chem.RemoveAllHs(Chem.Mol(lig_mol))
    counts: dict[str, int] = {}
    for atom in m.GetAtoms():
        sym = atom.GetSymbol()
        counts[sym] = counts.get(sym, 0) + 1
        raw = f"{sym.upper()}{counts[sym]}"
        pname = f" {raw:<3s}" if (len(sym) == 1 and len(raw) <= 3) else f"{raw:<4s}"[:4]
        info = Chem.AtomPDBResidueInfo()
        info.SetResidueName("LIG")
        info.SetChainId("C")
        info.SetResidueNumber(1)
        info.SetIsHeteroAtom(True)
        info.SetName(pname)
        info.SetOccupancy(1.0)
        info.SetTempFactor(20.0)
        atom.SetMonomerInfo(info)

    max_ser = max(
        int(ln[6:11])
        for ln in rec_lines
        if ln.startswith(("ATOM  ", "TER")) and ln[6:11].strip().isdigit()
    )
    out_lines = list(rec_lines)
    for ln in Chem.MolToPDBBlock(m, flavor=4).splitlines():
        if ln.startswith(("HETATM", "ATOM  ")):
            ser = int(ln[6:11]) + max_ser
            out_lines.append(f"{ln[:6]}{ser:5d}{ln[11:]}")
        elif ln.startswith("CONECT"):
            toks = [
                int(ln[i : i + 5]) + max_ser
                for i in range(6, len(ln), 5)
                if ln[i : i + 5].strip().isdigit()
            ]
            out_lines.append("CONECT" + "".join(f"{t:5d}" for t in toks))
    out_lines.append("END")
    out_pdb.parent.mkdir(parents=True, exist_ok=True)
    out_pdb.write_text("\n".join(out_lines) + "\n", encoding="utf-8")


def load_blind_targets_csv(csv_path: Path) -> list[tuple[str, str]]:
    """Read ``(target_id, smiles)`` rows from the Blind-400 SMILES CSV."""
    if not csv_path.is_file():
        fallback = Path("data/triage/openbind-blind-challenge-1-TEST-BLINDED.csv")
        if fallback.is_file():
            csv_path = fallback
        else:
            msg = f"Missing Blind-400 SMILES CSV: {csv_path}"
            raise Track1PhysicsError(msg)
    rows: list[tuple[str, str]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            tid = (
                row.get("Molecule_Name")
                or row.get("Molecule Name")
                or row.get("molecule_name")
                or ""
            ).strip()
            smi = (row.get("SMILES") or row.get("smiles") or "").strip()
            if tid and smi:
                rows.append((tid, smi))
    return rows


def package_deterministic_zip(pdb_paths: list[Path], out_zip: Path) -> str:
    """Package PDB paths into a reproducible fixed-timestamp ZIP and return its SHA-256."""
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for p in sorted(pdb_paths, key=lambda x: x.name):
            zi = zipfile.ZipInfo(p.name, date_time=ZIP_FIXED_DT)
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = 0o644 << 16
            zout.writestr(zi, p.read_bytes())
    h = hashlib.sha256()
    with out_zip.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
