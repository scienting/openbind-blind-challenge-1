#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Stage-0 bootstrap: extract canonical 195-aa (1,476 heavy-atom) 7H2O reference PDB.

Extracts Chain A (NS2B 50-88) and Chain B (NS3 16-171) directly from the raw
provsnap-locked ``pdb_00007h2o.cif.gz`` mmCIF in its native crystal frame with
single highest-occupancy altlocs, zero hydrogens, zero OXT, and exact 2 TER
records. This breaks the Stage-1a <-> Stage-1b circular bootstrap dependency so
``mode=full_gpu`` runs cleanly from a fresh repository clone.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import gemmi

CHAIN_A_RANGE: tuple[int, int] = (50, 88)
CHAIN_B_RANGE: tuple[int, int] = (16, 171)
EXPECTED_CHAIN_A_RES: int = 39
EXPECTED_CHAIN_B_RES: int = 156
EXPECTED_HEAVY_ATOMS: int = 1476


def _select_best_heavy_atoms(res: gemmi.Residue) -> list[gemmi.Atom]:
    """Select one highest-occupancy heavy atom per atom name (excluding OXT)."""
    by_name: dict[str, list[gemmi.Atom]] = {}
    for atom in res:
        if atom.is_hydrogen():
            continue
        aname = atom.name.strip()
        if aname == "OXT":
            continue
        by_name.setdefault(aname, []).append(atom)

    selected: list[gemmi.Atom] = []
    for atoms in by_name.values():
        if len(atoms) == 1:
            selected.append(atoms[0])
            continue
        atoms_sorted = sorted(
            atoms,
            key=lambda a: (
                -round(a.occ, 4),
                0 if a.altloc in ("\x00", " ", "") else (1 if a.altloc == "A" else 2),
                a.altloc,
                a.b_iso,
            ),
        )
        selected.append(atoms_sorted[0])
    return selected


def extract_canonical_7h2o_pdb(raw_cif: Path, out_pdb: Path) -> dict[str, int | str]:
    """Extract canonical 195-residue, 1,476-heavy-atom 7H2O reference PDB.

    Args:
        raw_cif: Path to raw ``pdb_00007h2o.cif.gz`` mmCIF.
        out_pdb: Destination PDB path.

    Returns:
        Summary dictionary with atom/residue counts and SHA-256 checksum.

    Raises:
        FileNotFoundError: If ``raw_cif`` does not exist.
        ValueError: If extracted topology does not match the canonical 195-aa / 1,476-atom spec.
    """
    if not raw_cif.is_file():
        msg = f"Missing raw 7H2O mmCIF: {raw_cif}"
        raise FileNotFoundError(msg)

    st = gemmi.read_structure(str(raw_cif))
    st.setup_entities()

    out_st = gemmi.Structure()
    out_st.name = "7H2O"
    out_model = gemmi.Model("1")
    n_heavy = 0

    for chain_id, (start_res, end_res) in (
        ("A", CHAIN_A_RANGE),
        ("B", CHAIN_B_RANGE),
    ):
        src_ch = st[0].find_chain(chain_id)
        if src_ch is None:
            msg = f"Chain {chain_id} not found in {raw_cif}"
            raise ValueError(msg)
        poly_by_num = {
            int(r.seqid.num): r
            for r in src_ch
            if r.entity_type == gemmi.EntityType.Polymer and r.seqid.num is not None
        }
        out_ch = gemmi.Chain(chain_id)
        for rnum in range(start_res, end_res + 1):
            src_res = poly_by_num.get(rnum)
            if src_res is None:
                msg = f"Missing canonical residue {chain_id}:{rnum} in {raw_cif}"
                raise ValueError(msg)
            new_res = gemmi.Residue()
            new_res.name = src_res.name
            new_res.seqid = gemmi.SeqId(rnum, " ")
            new_res.entity_type = gemmi.EntityType.Polymer
            for atom in _select_best_heavy_atoms(src_res):
                na = gemmi.Atom()
                na.name = atom.name.strip()
                na.element = atom.element
                na.occ = 1.0
                na.b_iso = atom.b_iso
                na.altloc = "\x00"
                na.pos = atom.pos
                new_res.add_atom(na)
                n_heavy += 1
            out_ch.add_residue(new_res)
        out_model.add_chain(out_ch)

    out_st.add_model(out_model)
    out_st.add_entity_types()

    clean_lines = [
        ln
        for ln in out_st.make_pdb_string().splitlines()
        if ln.startswith(("ATOM  ", "TER", "END"))
    ]
    n_ter = sum(1 for ln in clean_lines if ln.startswith("TER"))
    if n_ter != 2:
        msg = f"Expected exactly 2 TER records in canonical 7H2O PDB, got {n_ter}"
        raise ValueError(msg)
    if n_heavy != EXPECTED_HEAVY_ATOMS:
        msg = f"Expected {EXPECTED_HEAVY_ATOMS} heavy atoms in canonical 7H2O PDB, got {n_heavy}"
        raise ValueError(msg)

    out_pdb.parent.mkdir(parents=True, exist_ok=True)
    payload = "\n".join(clean_lines) + "\n"
    out_pdb.write_text(payload, encoding="utf-8")

    # Reload verification
    chk = gemmi.read_structure(str(out_pdb))
    n_a = len(chk[0]["A"])
    n_b = len(chk[0]["B"])
    if n_a != EXPECTED_CHAIN_A_RES or n_b != EXPECTED_CHAIN_B_RES:
        msg = f"Unexpected residue counts after reload: A={n_a}, B={n_b}"
        raise ValueError(msg)

    return {
        "raw_cif": str(raw_cif),
        "out_pdb": str(out_pdb),
        "n_res_chain_a": n_a,
        "n_res_chain_b": n_b,
        "n_heavy_atoms": n_heavy,
        "n_ter": n_ter,
        "sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw-cif",
        type=Path,
        default=Path("data/raw/openbind1_inputs/files/pdb_00007h2o.cif.gz"),
        help="Path to provsnap-locked raw 7H2O mmCIF.",
    )
    parser.add_argument(
        "--out-pdb",
        type=Path,
        default=Path("data/holo_library/ref_7h2o_canonical.pdb"),
        help="Output canonical 1,476-atom 7H2O reference PDB.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run canonical 7H2O reference extraction."""
    args = parse_args(argv)
    summary = extract_canonical_7h2o_pdb(args.raw_cif, args.out_pdb)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
