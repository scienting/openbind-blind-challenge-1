# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Chemically typed pH-4.8 ligand and protein pharmacophore atom typing for 3D PLIF audits."""

from __future__ import annotations

import dataclasses

import gemmi
import numpy as np
from numpy.typing import NDArray
from rdkit import Chem
from rdkit.Chem import rdDetermineBonds

from scienting.openbind1 import scoring
from scienting.openbind1.postmortem.chem_utils import nonchiral_matches
from scienting.openbind1.postmortem.types import PostmortemError
from scienting.openbind1.prep.protonation import protonate_ligand_ph48

FloatArray = NDArray[np.float64]

_PAT_NITRO = Chem.MolFromSmarts("[$([NX3+](=O)[O-]),$([NX3](=O)=O)]")
_PAT_AMIDINIUM = Chem.MolFromSmarts("[#6X3](~[#7X3])~[#7X3]")
_PAT_PARA_AMINOPYRIDINIUM = Chem.MolFromSmarts("[nX3+;r6]1:[c,n]:[c,n]:c(-[NX3]):[c,n]:[c,n]:1")
_PAT_CARBOXYLATE = Chem.MolFromSmarts("[CX3](=O)[OX1-]")
_PAT_ACID_OXY = Chem.MolFromSmarts("[S,P](=O)[OX1-]")
_PAT_AMIDE_LIKE_N = Chem.MolFromSmarts("[$([NX3][C,S]=O),$([NX3]C=S)]")
_PAT_NON_HBA_N = Chem.MolFromSmarts("[$([nX3]),$([NX3][C,S]=O),$([NX3]C=S)]")

_PROT_ANIONIC: frozenset[tuple[str, str]] = frozenset(
    {("ASP", "OD1"), ("ASP", "OD2"), ("GLU", "OE1"), ("GLU", "OE2")}
)
# Neutral catalytic B:HIS51 is modeled as HID throughout Stage 01-09; exclude HIS from cationic SB.
_PROT_CATIONIC: frozenset[tuple[str, str]] = frozenset(
    {("ARG", "NE"), ("ARG", "NH1"), ("ARG", "NH2"), ("LYS", "NZ")}
)
_PROT_SIDECHAIN_HBD: frozenset[tuple[str, str]] = frozenset(
    {
        ("ARG", "NE"),
        ("ARG", "NH1"),
        ("ARG", "NH2"),
        ("ASN", "ND2"),
        ("GLN", "NE2"),
        ("HIS", "ND1"),
        ("HIS", "NE2"),
        ("LYS", "NZ"),
        ("SER", "OG"),
        ("THR", "OG1"),
        ("TRP", "NE1"),
        ("TYR", "OH"),
    }
)
_PROT_SIDECHAIN_HBA: frozenset[tuple[str, str]] = frozenset(
    {
        ("ASP", "OD1"),
        ("ASP", "OD2"),
        ("GLU", "OE1"),
        ("GLU", "OE2"),
        ("ASN", "OD1"),
        ("GLN", "OE1"),
        ("HIS", "ND1"),
        ("HIS", "NE2"),
        ("SER", "OG"),
        ("THR", "OG1"),
        ("TYR", "OH"),
    }
)
_PROT_APOLAR_CARBONS: dict[str, frozenset[str]] = {
    "ALA": frozenset({"CB"}),
    "ARG": frozenset({"CB", "CG"}),
    "ASN": frozenset({"CB"}),
    "ASP": frozenset({"CB"}),
    "CYS": frozenset({"CB"}),
    "GLN": frozenset({"CB", "CG"}),
    "GLU": frozenset({"CB", "CG"}),
    "HIS": frozenset({"CB"}),
    "ILE": frozenset({"CB", "CG1", "CG2", "CD1"}),
    "LEU": frozenset({"CB", "CG", "CD1", "CD2"}),
    "LYS": frozenset({"CB", "CG", "CD"}),
    "MET": frozenset({"CB", "CG", "CE"}),
    "PHE": frozenset({"CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ"}),
    "PRO": frozenset({"CB", "CG"}),
    "THR": frozenset({"CG2"}),
    "TRP": frozenset({"CB", "CD2", "CE3", "CZ2", "CZ3", "CH2"}),
    "TYR": frozenset({"CB", "CG", "CD1", "CD2", "CE1", "CE2"}),
    "VAL": frozenset({"CB", "CG1", "CG2"}),
}


@dataclasses.dataclass(frozen=True, slots=True)
class AtomPharmType:
    """Chemically typed pharmacophore flags for one heavy atom."""

    hbd: bool
    hba: bool
    cationic: bool
    anionic: bool
    hydrophobic: bool


def type_protein_atom(rname: str, aname: str, elem: str) -> AtomPharmType:
    """Return chemically typed pharmacophore flags for a standard amino-acid heavy atom."""
    rn, an, el = rname.upper(), aname.upper(), elem.upper()
    return AtomPharmType(
        hbd=(an == "N" and rn != "PRO") or ((rn, an) in _PROT_SIDECHAIN_HBD),
        hba=an in ("O", "OXT") or ((rn, an) in _PROT_SIDECHAIN_HBA),
        cationic=(rn, an) in _PROT_CATIONIC,
        anionic=(rn, an) in _PROT_ANIONIC,
        hydrophobic=el == "C" and an in _PROT_APOLAR_CARBONS.get(rn, frozenset()),
    )


def _types_from_protonated_mol(prot_mol: Chem.Mol) -> list[AtomPharmType]:
    """Compute per-heavy-atom pharmacophore flags on a pH-4.8 protonated RDKit molecule."""
    nitro_atoms = {i for m in prot_mol.GetSubstructMatches(_PAT_NITRO) for i in m}
    amide_like_n = {m[0] for m in prot_mol.GetSubstructMatches(_PAT_AMIDE_LIKE_N)}
    non_hba_n = {m[0] for m in prot_mol.GetSubstructMatches(_PAT_NON_HBA_N)}
    formal_cationic: frozenset[int] = frozenset(
        a.GetIdx()
        for a in prot_mol.GetAtoms()
        if a.GetFormalCharge() > 0 and a.GetIdx() not in nitro_atoms
    )
    cationic_idx: set[int] = set(formal_cationic)
    for m in prot_mol.GetSubstructMatches(_PAT_AMIDINIUM):
        c_idx = m[0]
        n_nbs: list[int] = []
        for nb in prot_mol.GetAtomWithIdx(c_idx).GetNeighbors():
            ni = nb.GetIdx()
            if (
                nb.GetAtomicNum() != 7
                or nb.GetTotalDegree() != 3
                or ni in nitro_atoms
                or ni in amide_like_n
            ):
                continue
            bond = prot_mol.GetBondBetweenAtoms(c_idx, ni)
            if nb.GetIsAromatic() and (bond is None or not bond.GetIsAromatic()):
                continue
            n_nbs.append(ni)
        if any(ni in formal_cationic for ni in n_nbs):
            cationic_idx.update(n_nbs)
    for m in prot_mol.GetSubstructMatches(_PAT_PARA_AMINOPYRIDINIUM):
        if m[0] in formal_cationic and m[4] not in nitro_atoms and m[4] not in amide_like_n:
            cationic_idx.add(m[4])
    anionic_idx: set[int] = {
        a.GetIdx()
        for a in prot_mol.GetAtoms()
        if a.GetFormalCharge() < 0 and a.GetIdx() not in nitro_atoms
    }
    for pat in (_PAT_CARBOXYLATE, _PAT_ACID_OXY):
        for m in prot_mol.GetSubstructMatches(pat):
            for nb in prot_mol.GetAtomWithIdx(m[0]).GetNeighbors():
                if nb.GetAtomicNum() == 8 and nb.GetTotalDegree() == 1:
                    anionic_idx.add(nb.GetIdx())
    out: list[AtomPharmType] = []
    for atom in prot_mol.GetAtoms():
        idx, z, q = atom.GetIdx(), atom.GetAtomicNum(), int(atom.GetFormalCharge())
        hbd = z in (7, 8) and int(atom.GetTotalNumHs()) > 0
        hba = (z == 8 and q <= 0) or (
            z == 7 and q <= 0 and idx not in non_hba_n and idx not in cationic_idx
        )
        hyd = z == 6 and all(nb.GetAtomicNum() in (1, 6) for nb in atom.GetNeighbors())
        out.append(AtomPharmType(hbd, hba, idx in cationic_idx, idx in anionic_idx, hyd))
    return out


def _type_ligand_from_3d_geometry(l_xyz: FloatArray, l_elems: list[str]) -> list[AtomPharmType]:
    """Conservative 3D-geometry fallback when canonical SMILES is not provided."""
    n = len(l_elems)
    pdb_lines = [
        f"HETATM{i + 1:5d} {el:<4s} LIG C   1    "
        f"{l_xyz[i, 0]:8.3f}{l_xyz[i, 1]:8.3f}{l_xyz[i, 2]:8.3f}  1.00 20.00          {el:>2s}"
        for i, el in enumerate(l_elems)
    ]
    raw = Chem.MolFromPDBBlock(
        "\n".join([*pdb_lines, "END"]) + "\n", sanitize=False, removeHs=True, proximityBonding=False
    )
    adj: list[list[int]] = [[] for _ in range(n)]
    if raw is not None and raw.GetNumAtoms() == n:
        rdDetermineBonds.DetermineConnectivity(raw)
        for bond in raw.GetBonds():
            u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            adj[u].append(v)
            adj[v].append(u)
    carbonyl_c = {
        i
        for i, el in enumerate(l_elems)
        if el == "C"
        and any(
            l_elems[nb] == "O"
            and len(adj[nb]) == 1
            and float(np.linalg.norm(l_xyz[i] - l_xyz[nb])) <= 1.30
            for nb in adj[i]
        )
    }
    carbonyl_o = {
        nb
        for ci in carbonyl_c
        for nb in adj[ci]
        if l_elems[nb] == "O"
        and len(adj[nb]) == 1
        and float(np.linalg.norm(l_xyz[ci] - l_xyz[nb])) <= 1.30
    }
    amide_n = {
        i for i, el in enumerate(l_elems) if el == "N" and any(nb in carbonyl_c for nb in adj[i])
    }
    out: list[AtomPharmType] = []
    for i, el in enumerate(l_elems):
        deg = len(adj[i])
        if el == "C":
            hyd = all(l_elems[nb] == "C" for nb in adj[i])
            out.append(AtomPharmType(False, False, False, False, hyd))
        elif el == "O":
            out.append(AtomPharmType(i not in carbonyl_o and deg <= 1, True, False, False, False))
        elif el == "N":
            out.append(AtomPharmType(deg <= 2, i not in amide_n and deg <= 3, False, False, False))
        else:
            out.append(AtomPharmType(False, False, False, False, False))
    return out


def type_ligand_atoms(
    lig_amap: dict[str, tuple[FloatArray, str, float, float]],
    *,
    smiles: str | None = None,
) -> list[AtomPharmType]:
    """Compute pH-4.8 chemically typed pharmacophore flags aligned to ``lig_amap`` heavy atoms."""
    l_names = list(lig_amap)
    l_xyz = np.array([lig_amap[n][0] for n in l_names], dtype=np.float64)
    l_elems = [lig_amap[n][1].upper() for n in l_names]
    if not smiles:
        return _type_ligand_from_3d_geometry(l_xyz, l_elems)

    prot_mol, _, _ = protonate_ligand_ph48(smiles, v2_ph48=True, neutralize_all_carboxylates=False)
    prot_types = _types_from_protonated_mol(prot_mol)

    lig_st = gemmi.Structure()
    m0, ch, res = gemmi.Model(1), gemmi.Chain("C"), gemmi.Residue()
    res.name, res.seqid = "LIG", gemmi.SeqId("1")
    for aname, (xyz, elem, b_iso, occ) in lig_amap.items():
        at = gemmi.Atom()
        at.name, at.element = aname, gemmi.Element(elem)
        at.pos = gemmi.Position(float(xyz[0]), float(xyz[1]), float(xyz[2]))
        at.b_iso, at.occ = float(b_iso), float(occ)
        res.add_atom(at)
    ch.add_residue(res)
    m0.add_chain(ch)
    lig_st.add_model(m0)

    ext_mol, ext_coords_raw = scoring.extract_ligand_mol_from_structure(lig_st, "LIG", smiles)
    ext_coords = np.asarray(ext_coords_raw, dtype=np.float64)
    matches = nonchiral_matches(prot_mol, ext_mol)
    if not matches or ext_coords.shape[0] != len(l_names):
        raise PostmortemError("Failed to align pH-4.8 protonated ligand topology to 3D LIG atoms")
    ext_to_lig: list[int] = []
    used: set[int] = set()
    for pt in ext_coords:
        dists = np.linalg.norm(l_xyz - pt[None, :], axis=1)
        cand = int(np.argmin(dists))
        if float(dists[cand]) > 1.0e-3 or cand in used:
            raise PostmortemError("Ambiguous 3D coordinate alignment during ligand atom typing")
        used.add(cand)
        ext_to_lig.append(cand)
    # Combine across graph automorphisms so typing is invariant to heavy-atom PDB ordering.
    aligned_flags: list[list[bool]] = [[False, False, False, False, False] for _ in l_names]
    covered = [False] * len(l_names)
    for m_map in matches:
        for prot_i, ext_i in enumerate(m_map):
            li, pt = ext_to_lig[ext_i], prot_types[prot_i]
            covered[li] = True
            af = aligned_flags[li]
            af[0] = af[0] or pt.hbd
            af[1] = af[1] or pt.hba
            af[2] = af[2] or pt.cationic
            af[3] = af[3] or pt.anionic
            af[4] = af[4] or pt.hydrophobic
    if not all(covered):
        raise PostmortemError("Incomplete ligand atom typing alignment")
    return [AtomPharmType(*af) for af in aligned_flags]
