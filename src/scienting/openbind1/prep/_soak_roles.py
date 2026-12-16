# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""AMBER14/TIP3P soak-shell parser, MMFF94s ligand NB extractor, and H-bond role classifiers."""

from __future__ import annotations

import importlib.util
import math
import os
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

_REPO_ROOT = Path(__file__).resolve().parents[4]
_AMBER_PARAM_CACHE: dict[str, dict[str, tuple[float, float, float]]] | None = None

ELEM_RVDW: dict[str, float] = {
    "H": 1.20,
    "B": 1.92,
    "C": 1.70,
    "N": 1.55,
    "O": 1.52,
    "F": 1.47,
    "P": 1.80,
    "S": 1.80,
    "CL": 1.75,
    "BR": 1.85,
    "I": 1.98,
    "SE": 1.90,
    "SI": 2.10,
}

ELEM_LJ_FALLBACK: dict[str, tuple[float, float]] = {
    "H": (2.50, 0.015),
    "C": (3.40, 0.109),
    "N": (3.25, 0.170),
    "O": (3.00, 0.210),
    "F": (3.12, 0.061),
    "P": (3.74, 0.200),
    "S": (3.56, 0.250),
    "CL": (3.47, 0.265),
    "BR": (3.73, 0.320),
    "I": (4.00, 0.400),
}

_STANDARD_AA_3: frozenset[str] = frozenset(
    ("ALA", "ARG", "ASH", "ASN", "ASP", "CYM", "CYS", "CYX", "GLH", "GLN")
).union(
    ("GLU", "GLY", "HID", "HIE", "HIP", "HIS", "HYP", "ILE", "LEU", "LYN"),
    ("LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL"),
)

# Hydrogen atom names that are exclusively N/O/S-bonded across all AMBER14/TIP3P residues.
_UNCONDITIONAL_POLAR_H_ANAMES: frozenset[str] = frozenset(
    ("H", "HN", "HT1", "HT2", "HT3", "1H", "2H", "3H", "HE", "HG1", "HH")
).union(
    ("HH11", "HH12", "HH21", "HH22", "1HH1", "2HH1", "1HH2", "2HH2"),
    ("HE21", "HE22", "1HE2", "2HE2", "HN1", "HN2", "HZ1", "HW1", "HW2"),
)

# Ambiguous AMBER14 H atom names -> (residues where N/O/S-bonded, fallback charge threshold).
_AMBIGUOUS_POLAR_H_SPEC: dict[str, tuple[frozenset[str], float]] = {
    "HG": (frozenset(("SER", "CYS")), 0.18),
    "HD1": (frozenset(("HIS", "HID", "HIP", "HYP")), 0.30),
    "HD2": (frozenset(("ASH",)), 0.40),
    "HD21": (frozenset(("ASN",)), 0.35),
    "HD22": (frozenset(("ASN",)), 0.35),
    "1HD2": (frozenset(("ASN",)), 0.35),
    "2HD2": (frozenset(("ASN",)), 0.35),
    "HE1": (frozenset(("TRP",)), 0.30),
    "HE2": (frozenset(("HIS", "HIE", "HIP", "GLH")), 0.30),
    "HZ2": (frozenset(("LYS", "LYN")), 0.30),
    "HZ3": (frozenset(("LYS", "LYN")), 0.30),
}

# Halgren (1996b) MMFF94s vdW acceptor atom types (DA == "A") for N, O, and S.
_MMFF94_ACCEPTOR_ATOM_TYPES: frozenset[int] = frozenset(
    (6, 7, 8, 9, 10, 15, 16, 32, 35, 38, 40, 42)
).union((43, 44, 47, 48, 59, 62, 65, 66, 67, 70, 72, 76))


def _resolve_amber14_data_dir() -> Path:
    """Locate OpenMM's amber14 XML directory across Python versions and git worktrees."""
    env_dir = os.environ.get("OPENMM_AMBER14_DATA_DIR")
    if env_dir and Path(env_dir).exists():
        return Path(env_dir)
    if importlib.util.find_spec("openmm") is not None:
        spec = importlib.util.find_spec("openmm.app")
        if spec is not None and spec.origin is not None:
            cand = Path(spec.origin).resolve().parent / "data" / "amber14"
            if cand.exists():
                return cand
    roots = [_REPO_ROOT]
    git_ptr = _REPO_ROOT / ".git"
    if git_ptr.is_file():
        line = git_ptr.read_text(encoding="utf-8").splitlines()[0].strip()
        if line.startswith("gitdir:"):
            gd = Path(line.split(":", 1)[1].strip())
            gd = gd if gd.is_absolute() else (_REPO_ROOT / gd).resolve()
            if gd.parent.name == "worktrees" and gd.parents[1].name == ".git":
                roots.append(gd.parents[2])
    rel = "python3.*/site-packages/openmm/app/data/amber14"
    for root in roots:
        matches = sorted((root / ".pixi/envs/physics/lib").glob(rel))
        if matches:
            return matches[-1]
    return _REPO_ROOT / ".pixi/envs/physics/lib/python3.13/site-packages/openmm/app/data/amber14"


AMBER14_DATA_DIR = _resolve_amber14_data_dir()


def load_amber14_params() -> dict[str, dict[str, tuple[float, float, float]]]:
    """Load AMBER14/TIP3P `(charge_e, sigma_A, eps_kcal)` lookup by residue and atom name."""
    global _AMBER_PARAM_CACHE
    if _AMBER_PARAM_CACHE is not None:
        return _AMBER_PARAM_CACHE
    type_lj: dict[str, tuple[float, float]] = {}
    res_atoms: dict[str, dict[str, tuple[float, float, float]]] = {}
    for fname in ("protein.ff14SB.xml", "tip3p.xml"):
        xml_path = AMBER14_DATA_DIR / fname
        if not xml_path.exists():
            continue
        root = ET.parse(xml_path).getroot()
        for nb in root.findall(".//NonbondedForce/Atom"):
            t = nb.attrib.get("type")
            if t:
                sig_a = float(nb.attrib["sigma"]) * 10.0
                eps_kcal = float(nb.attrib["epsilon"]) / 4.184
                type_lj[t] = (1.0 if eps_kcal <= 0.0 else sig_a, eps_kcal)
        for res in root.findall(".//Residues/Residue"):
            res_atoms[res.attrib["name"]] = {
                at.attrib["name"]: (
                    float(at.attrib["charge"]),
                    *type_lj.get(at.attrib["type"], (3.4, 0.1)),
                )
                for at in res.findall("Atom")
            }
    _AMBER_PARAM_CACHE = res_atoms
    return res_atoms


def _resolve_amber_res_and_atom(
    rname: str,
    aname: str,
    aset: set[str],
    amber: dict[str, dict[str, tuple[float, float, float]]],
) -> tuple[str, str]:
    """Map PDB `(resname, aname)` to AMBER14/TIP3P `(amber_rname, aname_lookup)`."""
    arn = rname
    if rname == "HIS":
        arn = "HIP" if ("HD1" in aset and "HE2" in aset) else ("HID" if "HD1" in aset else "HIE")
    elif rname in ("WAT", "TIP3"):
        arn = "HOH"
    elif rname not in ("ACE", "NME"):
        if "H1" in aset and "H2" in aset and f"N{rname}" in amber:
            arn = f"N{rname}"
        elif "OXT" in aset and f"C{rname}" in amber:
            arn = f"C{rname}"
    if arn == "NME":
        an = "CH3" if aname == "C" else (f"HH3{aname[1]}" if aname in ("H1", "H2", "H3") else aname)
    elif arn == "ACE" and aname in ("H1", "H2", "H3"):
        an = f"HH3{aname[1]}"
    elif arn == "HOH":
        an = "O" if aname == "OW" else (f"H{aname[2]}" if aname in ("HW1", "HW2") else aname)
    else:
        an = aname
    return arn, an


def parse_soak_pdb_atoms(pdb_path: Path) -> dict[str, Any]:
    """Parse `receptors_soak_ph48/<REC>.pdb` into AMBER14/TIP3P arrays and H-bond metadata.

    Args:
        pdb_path: Path to a protonated soak-shell PDB file (`Chains A, B, D..I, W`).

    Returns:
        Dictionary with keys `xyz` `(n, 3)` in `A`, `q` `(n,)` in `e`, `sig` `(n,)` in `A`,
        `eps` `(n,)` in `kcal/mol`, `rvdw` `(n,)` in `A`, `is_heavy` `(n,)` bool, `chains` `(n,)`,
        `elems` `(n,)`, `anames` `(n,)`, and AMBER-resolved `resnames` `(n,)`.
    """
    amber = load_amber14_params()
    raw: list[tuple[str, str, str, str, str, float, float, float]] = []
    res_atoms_map: dict[tuple[str, str], set[str]] = {}
    with pdb_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.startswith(("ATOM  ", "HETATM")):
                continue
            aname, rname = line[12:16].strip(), line[17:20].strip().upper()
            chain, resi = line[21].strip(), line[22:27].strip()
            elem = (
                line[76:78].strip().upper() or "".join(c for c in aname if c.isalpha())[:1].upper()
            )
            raw.append(
                (
                    chain,
                    resi,
                    rname,
                    aname,
                    elem,
                    float(line[30:38]),
                    float(line[38:46]),
                    float(line[46:54]),
                )
            )
            res_atoms_map.setdefault((chain, resi), set()).add(aname)

    n = len(raw)
    xyz = np.empty((n, 3), dtype=np.float64)
    q = np.zeros(n, dtype=np.float64)
    sig = np.empty(n, dtype=np.float64)
    eps = np.empty(n, dtype=np.float64)
    rvdw = np.empty(n, dtype=np.float64)
    is_heavy = np.zeros(n, dtype=bool)
    chains: list[str] = []
    elems: list[str] = []
    anames: list[str] = []
    resnames: list[str] = []
    for i, (chain, resi, rname, aname, elem, x, y, z) in enumerate(raw):
        xyz[i] = (x, y, z)
        chains.append(chain)
        elems.append(elem)
        anames.append(aname)
        heavy = elem not in ("H", "D")
        is_heavy[i] = heavy
        rvdw[i] = ELEM_RVDW.get(elem, 1.70 if heavy else 1.20)
        arn, an_lk = _resolve_amber_res_and_atom(rname, aname, res_atoms_map[(chain, resi)], amber)
        resnames.append(arn)
        rmap = amber.get(arn, {})
        if an_lk in rmap:
            qi, si, ei = rmap[an_lk]
        elif aname == "H" and "H" in rmap:
            qi, si, ei = rmap["H"]
        else:
            si, ei = ELEM_LJ_FALLBACK.get(elem, (3.40, 0.10))
            qi = 0.0
        q[i], sig[i], eps[i] = qi, si, ei

    return {
        "xyz": xyz,
        "q": q,
        "sig": sig,
        "eps": eps,
        "rvdw": rvdw,
        "is_heavy": is_heavy,
        "chains": np.asarray(chains),
        "elems": np.asarray(elems),
        "anames": np.asarray(anames),
        "resnames": np.asarray(resnames),
    }


def _normalize_amber_resname(resname: str) -> str:
    """Normalize terminal 4-letter AMBER residue names (`NALA`, `CSER`) to 3-letter core."""
    rn = resname.strip().upper()
    if len(rn) == 4 and rn[0] in ("N", "C") and rn[1:] in _STANDARD_AA_3:
        return rn[1:]
    return "HOH" if rn in ("WAT", "TIP3") else rn


def _classify_rec_hbond_roles(
    rec_elems: np.ndarray,
    rec_anames: np.ndarray,
    rec_q: np.ndarray,
    rec_resnames: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Classify AMBER14/TIP3P receptor atoms into `(is_polar_h, is_acceptor)` boolean masks.

    `is_polar_h` matches only N/O/S-bonded `H`/`D` (excluding aromatic C-H `HIP:HE1/HD2`,
    `ACE`/`NME` methyl H, and all metals). `is_acceptor` matches only `O` (`q<=0`), `S` (`q<0`),
    and lone-pair `N` (`HID:NE2`, `HIE:ND1`, `LYN:NZ`), excluding cationic/donor/amide `N`.
    """
    n = len(rec_elems)
    is_polar_h = np.zeros(n, dtype=bool)
    is_acceptor = np.zeros(n, dtype=bool)
    for i in range(n):
        elem = str(rec_elems[i]).strip().upper()
        an = str(rec_anames[i]).strip().upper()
        qi = float(rec_q[i])
        rn = _normalize_amber_resname(str(rec_resnames[i])) if rec_resnames is not None else ""
        if elem in ("H", "D"):
            if an in _UNCONDITIONAL_POLAR_H_ANAMES:
                is_polar_h[i] = True
            elif an in ("H1", "H2", "H3"):
                is_polar_h[i] = (rn not in ("ACE", "NME")) if rn else (qi >= 0.16)
            elif an in _AMBIGUOUS_POLAR_H_SPEC:
                valid_res, q_min = _AMBIGUOUS_POLAR_H_SPEC[an]
                is_polar_h[i] = (rn in valid_res) if rn else (qi >= q_min)
        elif elem == "O":
            is_acceptor[i] = qi <= 0.0
        elif elem == "S":
            is_acceptor[i] = qi < 0.0
        elif elem == "N" and rn:
            is_acceptor[i] = (rn, an) in (("HID", "NE2"), ("HIE", "ND1"), ("LYN", "NZ"))
    return is_polar_h, is_acceptor


def _topo_lig_is_acceptor(atom: Chem.Atom) -> bool:
    """Topological MMFF94s `DA == 'A'` fallback when MMFF94s typing is unavailable."""
    z = atom.GetAtomicNum()
    if z not in (7, 8, 16) or atom.GetFormalCharge() > 0:
        return False
    if z == 16:
        return int(atom.GetTotalValence()) < 4
    if z == 7:
        if atom.GetIsAromatic() and atom.GetDegree() >= 3:
            return False
        for nb in atom.GetNeighbors():
            if nb.GetAtomicNum() != 6:
                continue
            has_pos_n, n_count = False, 0
            for b in nb.GetBonds():
                other = b.GetOtherAtom(nb)
                if other.GetAtomicNum() == 7:
                    n_count += 1
                    if other.GetIdx() != atom.GetIdx() and other.GetFormalCharge() > 0:
                        if not nb.GetIsAromatic() and b.GetBondType() == Chem.BondType.DOUBLE:
                            return False
                        has_pos_n = True
            if has_pos_n and n_count >= 3:
                return False
    return True


def _classify_lig_hbond_roles(
    mol_h: Chem.Mol,
    mmff_props: Any = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Classify explicit-H ligand atoms into MMFF94s-aligned `(is_polar_h, is_acceptor)` masks."""
    props = (
        mmff_props
        if mmff_props is not None
        else AllChem.MMFFGetMoleculeProperties(mol_h, mmffVariant="MMFF94s")  # type: ignore[attr-defined]
    )
    n = mol_h.GetNumAtoms()
    is_polar_h = np.zeros(n, dtype=bool)
    is_acceptor = np.zeros(n, dtype=bool)
    for i in range(n):
        atom = mol_h.GetAtomWithIdx(i)
        z = atom.GetAtomicNum()
        if z == 1:
            nbs = atom.GetNeighbors()
            is_polar_h[i] = bool(nbs and nbs[0].GetAtomicNum() in (7, 8, 16))
        elif z in (7, 8, 16) and atom.GetFormalCharge() <= 0:
            is_acceptor[i] = (
                (int(props.GetMMFFAtomType(i)) in _MMFF94_ACCEPTOR_ATOM_TYPES)
                if props is not None
                else _topo_lig_is_acceptor(atom)
            )
    return is_polar_h, is_acceptor


def _extract_lig_mmff_nb(
    mol_h: Chem.Mol,
    mmff_props: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return per-atom `(q, sigma_A, eps_kcal, rvdw_A)` arrays of shape `(n_lig,)`."""
    n = mol_h.GetNumAtoms()
    q = np.zeros(n, dtype=np.float64)
    sig = np.empty(n, dtype=np.float64)
    eps = np.empty(n, dtype=np.float64)
    rvdw = np.empty(n, dtype=np.float64)
    inv_2_16 = 1.0 / (2.0 ** (1.0 / 6.0))
    if mmff_props is None:
        AllChem.ComputeGasteigerCharges(mol_h)  # type: ignore[attr-defined]
    for i in range(n):
        atom = mol_h.GetAtomWithIdx(i)
        sym = atom.GetSymbol().upper()
        rvdw[i] = ELEM_RVDW.get(sym, 1.70)
        if mmff_props is not None:
            qi = float(mmff_props.GetMMFFPartialCharge(i))
            q[i] = qi if math.isfinite(qi) else 0.0
            vdw = mmff_props.GetMMFFVdWParams(i, i)
            if vdw is not None and vdw[0] > 0.1 and vdw[1] >= 0.0:
                sig[i], eps[i] = float(vdw[0]) * inv_2_16, float(vdw[1])
            else:
                sig[i], eps[i] = ELEM_LJ_FALLBACK.get(sym, (3.40, 0.10))
        else:
            qi = 0.0
            if atom.HasProp("_GasteigerCharge"):
                try:
                    qi = float(atom.GetProp("_GasteigerCharge"))
                except ValueError:
                    qi = 0.0
            q[i] = qi if math.isfinite(qi) else 0.0
            sig[i], eps[i] = ELEM_LJ_FALLBACK.get(sym, (3.40, 0.10))
    return q, sig, eps, rvdw
