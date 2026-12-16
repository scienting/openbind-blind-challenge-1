# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Resonance-symmetrized Aut_res(G) automorphisms and tautomer-safe A_nd (DEF-502 & DEF-508)."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize

from scienting.openbind1._resonance_core import (
    _RESONANCE_GROUP_SMARTS,
    _resonance_symmetrize_mol,
)
from scienting.openbind1._resonance_core import (
    enumerate_resonance_automorphisms as _enumerate_resonance_automorphisms_core,
)
from scienting.openbind1.prep import protonate_ligand_ph48
from scienting.openbind1.scoring import _neutralize_protonation_heavy
from scienting.openbind1.stage0_audit.types import (
    MAX_AUTOMORPHISM_MATCHES,
    Stage0AuditError,
)

FloatArray = NDArray[np.float64]

# Unmapped tautomer enumeration budget (bounded to avoid 9.1x blowup at 512/1024 while
# guaranteeing bit-exact serial-order invariance via upfront canonicalization + fail-closed
# modifiedAtoms exclusion on truncation).
HARDENED_MAX_TAUTOMERS: int = 128
HARDENED_MAX_TRANSFORMS: int = 256

# Conservative fallback SMARTS applied ONLY when unmapped tautomer enumeration truncates
# (status != Completed) so unreached tautomeric acceptors are excluded fail-closed.
_FALLBACK_TAUTOMERIC_ACCEPTOR_SMARTS: tuple[Chem.Mol, ...] = (
    Chem.MolFromSmarts("[O,N;H0;X1,X2]=[C,S,P]-[N,O,S;H1,H2]"),
    Chem.MolFromSmarts("[O;H0;X1]=[#6]-[#6;H1,H2,H3]"),
    Chem.MolFromSmarts("[nX2;H0;+0]:[c]:[nH,oH,sH,NH1,NH2,OH1]"),
)

__all__ = [
    "HARDENED_MAX_TAUTOMERS",
    "HARDENED_MAX_TRANSFORMS",
    "_RESONANCE_GROUP_SMARTS",
    "_resonance_symmetrize_mol",
    "classify_non_donor_acceptor_atoms",
    "enumerate_resonance_automorphisms",
    "map_a_nd_to_pose_indices",
    "resonance_invariant_rmsd",
]

# Strictly non-protonatable neutral O and weakly/non-basic sp/sp2 N candidate acceptors for A_nd:
#   - neutral H0 O (carbonyl/ether/ester/lactone/carbamate), excluding oxyacids/nitro/sulfinate
#   - sp nitrile N ([NX1]#[CX2])
#   - weakly basic sp2 heteroaromatic ring N (pyrimidine/pyrazine/oxazole/thiazole, excluding basic
#     single-N 6-ring pyridine and any N protonatable at pH 4.8 or tautomerizable)
# Planar delocalized tertiary amide N is excluded because its lone pair is amide-conjugated.
_NON_DONOR_ACCEPTOR_SMARTS: tuple[Chem.Mol, ...] = (
    Chem.MolFromSmarts(
        "[#8;H0;X1,X2;!$([O-]);!$(O=C-[OX1-,OX2H1]);!$(O=P-[OX1-,OX2H1]);"
        "!$(O=S(=O)-[OX1-,OX2H1]);!$(O=[N+][O-]);!$(O=S-[OX1-,OX2H1])]"
    ),
    Chem.MolFromSmarts("[NX1]#[CX2]"),
    Chem.MolFromSmarts("[nX2;H0;+0;!$([nX2;r6]1ccccc1)]"),
)

# Resonance-equivalent oxygen groups unconditionally excluded from neutral A_nd (DEF-502).
_EXCLUDED_RESONANCE_OXYGEN_SMARTS: tuple[Chem.Mol, ...] = (
    Chem.MolFromSmarts("[#8;D1]~[#7;+1](~[#8;D1])"),
    Chem.MolFromSmarts("[#8;D1]~[#16](~[#8;D1])"),
    Chem.MolFromSmarts("[#8;D1]~[#6](~[#8;D1])"),
    Chem.MolFromSmarts("[#8;D1]~[#15](~[#8;D1])"),
)

# Deterministic pH-7.4 ionization rules (deprotonate carboxylic/oxyacids; protonate strong bases).
_PAT_PH74_ACID_OH = Chem.MolFromSmarts("[OX2H1][CX3,SX4,SX3,PX4](=O)")
_PAT_PH74_STRONG_BASE_N = (
    Chem.MolFromSmarts(
        "[NX2;H1,H0;+0;!$(NC=[O,S]);!$(NS(=O));!$(NC#N);!$(N[N+](=O)[O-]);!$(N[O])]"
        "=C([NX3;!$(NC=[O,S]);!$(NS(=O))])"
        "[NX3;!$(NC=[O,S]);!$(NS(=O))]"
    ),
    Chem.MolFromSmarts(
        "[NX2;H1,H0;+0;!$(NC=[O,S]);!$(NS(=O));!$(NC#N);!$(N[N+](=O)[O-]);!$(N[O])]"
        "=C([#6])[NX3;!$(NC=[O,S]);!$(NS(=O))]"
    ),
    Chem.MolFromSmarts(
        "[NX3;H2,H1,H0;+0;!$(NC=[O,S]);!$(NS(=O));!$(N[a]);!$(N=*);!$(N#*);"
        "!$(NC=[N;!$([n])]);!$(NC=C);!$(N[N,O,F,Cl,Br,I])]"
    ),
)


def _canonicalize_atom_order(mol: Chem.Mol) -> tuple[Chem.Mol, list[int]]:
    """Renumber a heavy-atom Mol into canonical rank order ignoring ``AtomMapNum`` tags."""
    m = Chem.RemoveAllHs(Chem.Mol(mol))
    unmapped = Chem.Mol(m)
    for atom in unmapped.GetAtoms():
        atom.SetAtomMapNum(0)
    raw_ranks: Any = Chem.CanonicalRankAtoms(unmapped, breakTies=True)
    ranks: list[int] = [int(r) for r in raw_ranks]
    order = sorted(range(len(ranks)), key=lambda idx: ranks[idx])
    return Chem.RenumberAtoms(m, order), order


def _protonate_ligand_ph74_mapped(mol_mapped: Chem.Mol) -> Chem.Mol:
    """Apply serial-order-invariant pH-7.4 ionization preserving 1-based ``AtomMapNum`` tags."""
    canon_mol, order = _canonicalize_atom_order(mol_mapped)
    rw = Chem.RWMol(canon_mol)
    for match in rw.GetSubstructMatches(_PAT_PH74_ACID_OH):
        atom_o = rw.GetAtomWithIdx(match[0])
        atom_o.SetFormalCharge(-1)
        atom_o.SetNumExplicitHs(0)
        atom_o.SetNoImplicit(True)
        atom_o.UpdatePropertyCache()

    dmat = Chem.GetDistanceMatrix(rw)
    protonated = {
        a.GetIdx()
        for a in rw.GetAtoms()
        if a.GetFormalCharge() > 0
        and not (
            a.GetAtomicNum() == 7
            and any(nb.GetAtomicNum() == 8 and nb.GetFormalCharge() < 0 for nb in a.GetNeighbors())
        )
    }
    for pat in _PAT_PH74_STRONG_BASE_N:
        for match in rw.GetSubstructMatches(pat):
            idx = match[0]
            if rw.GetAtomWithIdx(idx).GetFormalCharge() != 0:
                continue
            if any(dmat[idx][p] <= 3 for p in protonated):
                continue
            atom_n = rw.GetAtomWithIdx(idx)
            atom_n.SetFormalCharge(1)
            atom_n.SetNumExplicitHs(0)
            atom_n.SetNoImplicit(False)
            atom_n.UpdatePropertyCache()
            protonated.add(idx)

    out_canon = rw.GetMol()
    Chem.SanitizeMol(out_canon)
    inv_order = [0] * len(order)
    for new_i, old_i in enumerate(order):
        inv_order[old_i] = new_i
    return Chem.RenumberAtoms(out_canon, inv_order)


def enumerate_resonance_automorphisms(
    ref_mol: Chem.Mol,
    pred_mol: Chem.Mol | None = None,
    *,
    max_matches: int = MAX_AUTOMORPHISM_MATCHES,
) -> tuple[tuple[int, ...], ...]:
    """Enumerate chirality-preserving resonance automorphisms ``Aut_res(G)``.

    Args:
        ref_mol: Reference RDKit molecule.
        pred_mol: Target RDKit molecule; defaults to ``ref_mol`` for self-automorphisms.
        max_matches: Hard upper cap on enumerated permutations (fail-closed if exceeded).

    Returns:
        Tuple of index permutations mapping ``ref_mol`` atom ``i`` to ``pred_mol`` atom ``perm[i]``.

    Raises:
        Stage0AuditError: If heavy-atom counts differ or ``|Aut_res(G)|`` hits ``max_matches``.
    """
    try:
        return _enumerate_resonance_automorphisms_core(ref_mol, pred_mol, max_matches=max_matches)
    except ValueError as exc:
        raise Stage0AuditError(str(exc)) from exc


def resonance_invariant_rmsd(
    coords_a: FloatArray,
    coords_b: FloatArray,
    mol_a: Chem.Mol,
    mol_b: Chem.Mol | None = None,
) -> float:
    """Compute exact resonance- and chirality-preserving heavy-atom RMSD between two poses."""
    if coords_a.shape != coords_b.shape or coords_a.ndim != 2 or coords_a.shape[1] != 3:
        msg = (
            f"Expected matching (N, 3) coordinate arrays, got {coords_a.shape} vs {coords_b.shape}"
        )
        raise Stage0AuditError(msg)
    if not (np.all(np.isfinite(coords_a)) and np.all(np.isfinite(coords_b))):
        msg = "Non-finite coordinates passed to resonance_invariant_rmsd"
        raise Stage0AuditError(msg)

    perms = enumerate_resonance_automorphisms(mol_a, mol_b)
    if not perms:
        msg = "No chirality-preserving resonance automorphisms found for RMSD computation"
        raise Stage0AuditError(msg)

    best = float("inf")
    for perm in perms:
        diff = coords_a - coords_b[list(perm)]
        rmsd = float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))
        if rmsd < best:
            best = rmsd
    return best


def _resonance_orbits(mol: Chem.Mol) -> dict[int, frozenset[int]]:
    """Partition heavy-atom indices into complete equivalence orbits under ``Aut_res(G)``."""
    perms = enumerate_resonance_automorphisms(mol, mol)
    n_atoms = Chem.RemoveAllHs(Chem.Mol(mol)).GetNumAtoms()
    orbit_sets: dict[int, set[int]] = {i: {i} for i in range(n_atoms)}
    for perm in perms:
        for i, j in enumerate(perm):
            orbit_sets[i].add(j)
    return {i: frozenset(s) for i, s in orbit_sets.items()}


def _enumerate_tautomers_unmapped(mol_mapped: Chem.Mol) -> tuple[list[Chem.Mol], set[int], bool]:
    """Enumerate stereo-preserving tautomers after canonicalizing and stripping ``AtomMapNum``.

    Returns ``(remapped_tautomers, modified_ref_indices, completed)``.
    """
    canon_mol, _ = _canonicalize_atom_order(mol_mapped)
    map_by_idx: list[int] = []
    expected_atomic_nums: list[int] = []
    unmapped = Chem.Mol(canon_mol)
    for atom in unmapped.GetAtoms():
        map_by_idx.append(int(atom.GetAtomMapNum()))
        expected_atomic_nums.append(int(atom.GetAtomicNum()))
        atom.SetAtomMapNum(0)

    enumerator = rdMolStandardize.TautomerEnumerator()
    enumerator.SetMaxTautomers(HARDENED_MAX_TAUTOMERS)
    enumerator.SetMaxTransforms(HARDENED_MAX_TRANSFORMS)
    enumerator.SetRemoveSp3Stereo(False)
    enumerator.SetRemoveBondStereo(False)
    res = enumerator.Enumerate(unmapped)
    completed = bool(res.status == rdMolStandardize.TautomerEnumeratorStatus.Completed)

    mod_ref_idxs: set[int] = {
        map_by_idx[int(i)] - 1
        for i in res.modifiedAtoms
        if 0 <= int(i) < len(map_by_idx) and map_by_idx[int(i)] >= 1
    }
    remapped_tauts: list[Chem.Mol] = []
    for taut in res.tautomers:
        tm = Chem.RemoveAllHs(Chem.Mol(taut))
        if tm.GetNumAtoms() != len(map_by_idx):
            continue
        if [int(a.GetAtomicNum()) for a in tm.GetAtoms()] != expected_atomic_nums:
            continue
        for idx, mnum in enumerate(map_by_idx):
            tm.GetAtomWithIdx(idx).SetAtomMapNum(mnum)
        remapped_tauts.append(tm)
    return (remapped_tauts if remapped_tauts else [Chem.Mol(mol_mapped)]), mod_ref_idxs, completed


def _enumerate_tautomers(mol: Chem.Mol) -> list[Chem.Mol]:
    """Enumerate stereochemistry-preserving tautomers using the unmapped canonical engine."""
    tauts, _, _ = _enumerate_tautomers_unmapped(mol)
    return tauts


def classify_non_donor_acceptor_atoms(smiles: str) -> tuple[Chem.Mol, frozenset[int]]:
    """Identify strictly non-donating acceptor atom indices ``A_nd`` invariant to tautomers/order.

    Canonicalizes the heavy-atom graph upfront before stamping 1-based ``AtomMapNum`` tags,
    propagates identities across serial-order-invariant pH-7.4 and pH-4.8 microstates and
    unmapped stereochemistry-preserving tautomer enumeration, and fails closed on incomplete
    tautomer enumeration by excluding ``modifiedAtoms`` and conservative fallback tautomeric
    acceptors. Admits an ``Aut_res(G)`` orbit iff EVERY atom in that orbit across EVERY state has
    ``total_H == 0``, ``formal_charge == 0``, is not a resonance-equivalent oxyanion/nitro/
    sulfinate/sulfonate oxygen, and matches unambiguous non-protonatable acceptor SMARTS.

    Args:
        smiles: Ligand SMILES string in any atom order.

    Returns:
        Tuple ``(canonical_heavy_mol, a_nd_atom_indices)``.

    Raises:
        Stage0AuditError: If ``smiles`` cannot be parsed by RDKit.
    """
    raw = Chem.MolFromSmiles(smiles)
    if raw is None:
        msg = f"Invalid SMILES passed to classify_non_donor_acceptor_atoms: {smiles!r}"
        raise Stage0AuditError(msg)
    raw_noh = Chem.RemoveAllHs(raw)
    for atom in raw_noh.GetAtoms():
        atom.SetAtomMapNum(0)
    can_smi = Chem.MolToSmiles(raw_noh, isomericSmiles=True, canonical=True)
    can_parsed = Chem.MolFromSmiles(can_smi)
    if can_parsed is None:
        msg = f"Canonical SMILES round-trip failed for: {smiles!r}"
        raise Stage0AuditError(msg)
    mol_base, _ = _canonicalize_atom_order(can_parsed)
    n_atoms = mol_base.GetNumAtoms()

    mol_tagged = Chem.Mol(mol_base)
    for idx, atom in enumerate(mol_tagged.GetAtoms(), start=1):
        atom.SetAtomMapNum(idx)

    mol_p74 = _protonate_ligand_ph74_mapped(mol_tagged)
    tagged_smi = Chem.MolToSmiles(mol_tagged, isomericSmiles=True, canonical=False)
    mol_p48_raw, _, _ = protonate_ligand_ph48(tagged_smi)
    mol_p48 = Chem.RemoveAllHs(mol_p48_raw)

    orbits = _resonance_orbits(mol_base)

    candidate_idxs: set[int] = set()
    for pat in _NON_DONOR_ACCEPTOR_SMARTS:
        for match in mol_base.GetSubstructMatches(pat):
            candidate_idxs.add(int(match[0]))

    excluded_idxs: set[int] = set()
    for pat in _EXCLUDED_RESONANCE_OXYGEN_SMARTS:
        for match in mol_base.GetSubstructMatches(pat):
            excluded_idxs.add(int(match[0]))

    tauts_74, mod_74, ok_74 = _enumerate_tautomers_unmapped(mol_p74)
    tauts_48, mod_48, ok_48 = _enumerate_tautomers_unmapped(mol_p48)
    if not (ok_74 and ok_48):
        excluded_idxs.update(mod_74)
        excluded_idxs.update(mod_48)
        for state_base in (mol_base, mol_p74, mol_p48):
            for pat in _FALLBACK_TAUTOMERIC_ACCEPTOR_SMARTS:
                for match in state_base.GetSubstructMatches(pat):
                    at = state_base.GetAtomWithIdx(int(match[0]))
                    mnum = int(at.GetAtomMapNum())
                    excluded_idxs.add((mnum - 1) if mnum >= 1 else int(match[0]))

    all_states = [mol_tagged, mol_p74, mol_p48, *tauts_74, *tauts_48]
    for state_mol in all_states:
        if state_mol.GetNumAtoms() != n_atoms:
            continue
        for atom in state_mol.GetAtoms():
            map_num = atom.GetAtomMapNum()
            if map_num < 1 or map_num > n_atoms:
                continue
            ref_idx = map_num - 1
            if atom.GetTotalNumHs() > 0 or atom.GetFormalCharge() != 0:
                excluded_idxs.add(ref_idx)

    a_nd: set[int] = set()
    for idx, orbit in orbits.items():
        if idx in a_nd:
            continue
        if orbit.issubset(candidate_idxs) and orbit.isdisjoint(excluded_idxs):
            a_nd.update(orbit)
    return mol_base, frozenset(a_nd)


def map_a_nd_to_pose_indices(
    canonical_mol: Chem.Mol,
    a_nd_canonical: frozenset[int],
    pose_mol: Chem.Mol,
) -> frozenset[int]:
    """Map orbit-closed ``A_nd`` indices onto a 3D pose via ``Aut_res(G)`` (serial-order safe)."""
    if not a_nd_canonical:
        return frozenset()
    can_h = Chem.RemoveAllHs(Chem.Mol(canonical_mol))
    pose_h = Chem.RemoveAllHs(Chem.Mol(pose_mol))
    if can_h.GetNumAtoms() != pose_h.GetNumAtoms():
        msg = (
            f"Pose heavy-atom count ({pose_h.GetNumAtoms()}) does not match "
            f"canonical SMILES ({can_h.GetNumAtoms()})"
        )
        raise Stage0AuditError(msg)

    perms = enumerate_resonance_automorphisms(can_h, pose_h)
    if not perms:
        can_n = _neutralize_protonation_heavy(can_h)
        pose_n = _neutralize_protonation_heavy(pose_h)
        perms = enumerate_resonance_automorphisms(can_n, pose_n)
    if not perms:
        msg = "Failed to map A_nd onto 3D pose with chirality-preserving resonance matching"
        raise Stage0AuditError(msg)
    return frozenset(int(perms[0][i]) for i in a_nd_canonical)
