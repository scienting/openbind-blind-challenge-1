# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Shared resonance-symmetrized ``Aut_res(G)`` automorphism engine.

Extracted as a private zero-internal-dependency module so ``scoring.py``, ``validation/gates.py``,
and ``stage0_audit/resonance.py`` share one exact resonance-automorphism implementation without
circular imports.
"""

from __future__ import annotations

from rdkit import Chem

DEFAULT_MAX_AUTOMORPHISM_MATCHES: int = 4096

# Resonance groups whose Kekule bond-order and formal-charge asymmetry must be unified
# for graph automorphisms (DEF-502). Each entry is (name, pattern, terminal_only), where
# match[0] is the central atom and match[1:] are resonant partners.
_RESONANCE_GROUP_SMARTS: tuple[tuple[str, Chem.Mol, bool], ...] = (
    ("nitro", Chem.MolFromSmarts("[#7;+1](=[#8;D1])([#8;D1;-1])"), True),
    ("sulfinate_acid", Chem.MolFromSmarts("[#16](=[#8;D1])([#8;D1])"), True),
    ("sulfonate_acid", Chem.MolFromSmarts("[#16](=[#8;D1])(=[#8;D1])([#8;D1])"), True),
    ("carboxylate", Chem.MolFromSmarts("[#6](=[#8;D1])([#8;D1])"), True),
    ("phosphonate", Chem.MolFromSmarts("[#15](=[#8;D1])([#8;D1])"), True),
    ("amidinium", Chem.MolFromSmarts("[#6;X3;!a](=[#7;D1,D2;!a])([#7;D1,D2;!a])"), False),
    (
        "guanidinium",
        Chem.MolFromSmarts("[#6;X3;!a](=[#7;D1,D2;!a])([#7;D1,D2;!a])([#7;D1,D2;!a])"),
        False,
    ),
)


def _resonance_symmetrize_mol(mol: Chem.Mol) -> Chem.Mol:
    """Return a heavy-atom copy with resonance groups symmetrized while keeping true chirality.

    Clears stale 3D ``ChiralTag`` and ``_CIPCode`` ONLY on centers with ``>= 2`` symmetrized
    resonance partners (e.g. pyramidal sulfinates ``O=S([O-])Ph`` and phosphinates
    ``Et-P(=O)([O-])Ph``) while strictly preserving genuine tetrahedral stereocenters and
    chiral sulfoxides ``C[S@](=O)Ph``.

    Args:
        mol: Input RDKit molecule (2D or 3D).

    Returns:
        Heavy-atom RDKit molecule with resonance bonds unified to ``ONEANDAHALF``.
    """
    m = Chem.RemoveAllHs(Chem.Mol(mol))
    if m.GetNumConformers() > 0:
        Chem.AssignStereochemistryFrom3D(m, replaceExistingTags=True)
    rw = Chem.RWMol(m)

    symmetrized_centers: set[int] = set()
    for _name, pat, terminal_only in _RESONANCE_GROUP_SMARTS:
        for match in rw.GetSubstructMatches(pat):
            center_idx = int(match[0])
            center_atom = rw.GetAtomWithIdx(center_idx)
            term_z = rw.GetAtomWithIdx(int(match[1])).GetAtomicNum()
            if terminal_only:
                partners = [
                    nb.GetIdx()
                    for nb in center_atom.GetNeighbors()
                    if nb.GetDegree() == 1 and nb.GetAtomicNum() == term_z
                ]
            else:
                partners = [int(i) for i in match[1:]]
            if len(partners) < 2:
                continue
            symmetrized_centers.add(center_idx)
            for pidx in partners:
                atom = rw.GetAtomWithIdx(pidx)
                atom.SetFormalCharge(0)
                atom.SetNumExplicitHs(0)
                atom.SetNoImplicit(True)
                bond = rw.GetBondBetweenAtoms(center_idx, pidx)
                if bond is not None:
                    bond.SetBondType(Chem.BondType.ONEANDAHALF)
                    bond.SetIsAromatic(False)

    for center_idx in symmetrized_centers:
        center = rw.GetAtomWithIdx(center_idx)
        center.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
        if center.HasProp("_CIPCode"):
            center.ClearProp("_CIPCode")

    out = rw.GetMol()
    out.UpdatePropertyCache(strict=False)
    return out


def enumerate_resonance_automorphisms(
    ref_mol: Chem.Mol,
    pred_mol: Chem.Mol | None = None,
    *,
    max_matches: int = DEFAULT_MAX_AUTOMORPHISM_MATCHES,
) -> tuple[tuple[int, ...], ...]:
    """Enumerate chirality-preserving resonance automorphisms ``Aut_res(G)``.

    Unifies Kekule bond orders and formal charges on nitro, sulfinate, sulfonate, carboxylate,
    phosphonate, amidinium, and guanidinium motifs while strictly preserving tetrahedral and
    E/Z stereochemistry.

    Args:
        ref_mol: Reference RDKit molecule.
        pred_mol: Target RDKit molecule; defaults to ``ref_mol`` for self-automorphisms.
        max_matches: Hard upper cap on enumerated permutations (fail-closed if exceeded).

    Returns:
        Tuple of index permutations mapping ``ref_mol`` atom ``i`` to ``pred_mol`` atom ``perm[i]``.

    Raises:
        ValueError: If heavy-atom counts differ or ``|Aut_res(G)|`` hits ``max_matches``.
    """
    target = ref_mol if pred_mol is None else pred_mol
    ref_sym = _resonance_symmetrize_mol(ref_mol)
    tgt_sym = _resonance_symmetrize_mol(target)
    if ref_sym.GetNumAtoms() != tgt_sym.GetNumAtoms():
        msg = (
            f"Heavy-atom count mismatch in Aut_res(G): "
            f"ref={ref_sym.GetNumAtoms()} vs pred={tgt_sym.GetNumAtoms()}"
        )
        raise ValueError(msg)

    matches = tgt_sym.GetSubstructMatches(
        ref_sym, uniquify=False, useChirality=True, maxMatches=max_matches
    )
    if len(matches) >= max_matches:
        msg = f"Resonance automorphism count hit fail-closed ceiling ({max_matches})"
        raise ValueError(msg)
    return tuple(tuple(int(i) for i in m) for m in matches)
