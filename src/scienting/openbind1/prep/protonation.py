# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Deterministic pH 4.8 ligand protonation, chemotype flagging, and clean Amber->PDBQT prep."""

from __future__ import annotations

from typing import Any

from rdkit import Chem

from scienting.openbind1.prep._water_h import (
    _TIP3P_OH,
    _WATER_H1_OFFSETS,
    _WATER_H2_OFFSETS,
    _build_water_lone_pair_vectors,
    _build_water_rotation_grid,
    optimize_water_hydrogens,
    write_clean_pdbqt_from_amber,
)

_PAT_CO2_MINUS = Chem.MolFromSmarts("[OX1-][CX3](=O)")
_PAT_COOH_NEUT = Chem.MolFromSmarts("[OX2H1][CX3](=O)")
_DEACT_N = "!$(NC=[O,S]);!$(NS(=O));!$(NC#N);!$(N[N+](=O)[O-])"
_PAT_GUANIDINE = Chem.MolFromSmarts(
    f"[NX2;H1,H0;+0;{_DEACT_N};!$(N[O])]=C([NX3;{_DEACT_N}])[NX3;{_DEACT_N}]"
)
_PAT_AMIDINE = Chem.MolFromSmarts(f"[NX2;H1,H0;+0;{_DEACT_N};!$(N[O])]=C([#6])[NX3;{_DEACT_N}]")
_PAT_ALIPH_AMINE = Chem.MolFromSmarts(
    "[NX3;H2,H1,H0;+0;!$(NC=[O,S]);!$(NS(=O));!$(N[a]);!$(N=*);!$(N#*);"
    "!$(NC=[N;!$([n])]);!$(NC=C);!$(N[N,O,F,Cl,Br,I])]"
)
_EXO_AMINO = "[NX3;H2,H1,H0;+0;!$(NC=[O,S]);!$(NS(=O));!$(N([a])[a]);!$(N=*);!$(N[N,O])]"
_PAT_2_AMINOPYRIDINE = Chem.MolFromSmarts(f"[nX2;r6;+0]:c(-{_EXO_AMINO})")
_PAT_4_AMINOPYRIDINE_GEN = Chem.MolFromSmarts(
    f"[nX2;r6;+0]1:[c,n]:[c,n]:c(-{_EXO_AMINO}):[c,n]:[c,n]:1"
)
_PAT_3_AMINOPYRIDINE = Chem.MolFromSmarts(
    "[nX2;r6;+0]1:[c]:c(-[NX3;H2,H1;+0;!$(NC=[O,S]);!$(NS(=O));!$(N([a])[a]);!$(N=*);!$(N[N,O])])"
    ":[c]:[c]:[c]:1"
)
_PAT_IMIDAZOLE = Chem.MolFromSmarts("[nX2;+0]1:[c]:[nX3]:[c]:[c]:1")
_PAT_BENZIMIDAZOLE = Chem.MolFromSmarts("[nX2;+0]1:[c]:[nX3]:c2ccccc12")

_CHEMOTYPE_SMARTS: dict[str, Chem.Mol] = {
    "aldehyde": Chem.MolFromSmarts("[CX3H1](=O)[#6]"),
    "isatin": Chem.MolFromSmarts("O=C1C(=O)[#7]c2ccccc12"),
    "alpha_ketoamide": Chem.MolFromSmarts("[#6]C(=O)C(=O)[NX3]"),
    "michael_acceptor": Chem.MolFromSmarts(
        "[CX3;R0,r5,r6;!a]=[CX3;R0,r5,r6;!a]-[CX3](=O)[#6,#7,#8,H]"
    ),
    "carboxylic_acid": Chem.MolFromSmarts("[CX3](=O)[OX2H1,OX1-]"),
    "nitrile": Chem.MolFromSmarts("[CX2]#[NX1]"),
    "iodine": Chem.MolFromSmarts("[#53]"),
    "acidic_tetrazole": Chem.MolFromSmarts("[$(c1nnn[nH,n-]1),$(c1nn[nH,n-]n1)]"),
    "secondary_piperazine": Chem.MolFromSmarts(
        "[NX3H1;r6;!$(N[a]);!$(NC=[O,S]);!$(NS(=O))]1CC"
        "[NX3H1,NX3H0;r6;!$(N[a]);!$(NC=[O,S]);!$(NS(=O))]CC1"
    ),
    "cyclic_aniline": Chem.MolFromSmarts("[NX3H1,NX3H0;r5,r6;!$(NC=[O,S]);!$(NS(=O))](-[c])-[CX4]"),
}

_HALOGEN_EWG_Z_V1: frozenset[int] = frozenset({9, 17})
_HALOGEN_EWG_Z_V2: frozenset[int] = frozenset({9, 17, 35})
_INDUCTIVE_HETERO_Z: frozenset[int] = frozenset({7, 8, 9, 16, 17, 35, 53})


def _ext_ewgs(rw: Chem.RWMol, atoms: set[int], excluded: set[int], ewg_atoms: set[int]) -> set[int]:
    return {
        nb.GetIdx()
        for ra in atoms
        for nb in rw.GetAtomWithIdx(ra).GetNeighbors()
        if nb.GetIdx() not in excluded and nb.GetIdx() in ewg_atoms
    }


def _is_multi_bonded_c_ewg(mol: Chem.Mol, atom: Chem.Atom) -> bool:
    ai = atom.GetIdx()
    return atom.GetAtomicNum() == 6 and any(
        nb.GetAtomicNum() in (7, 8)
        and mol.GetBondBetweenAtoms(ai, nb.GetIdx()).GetBondTypeAsDouble() >= 2.0
        for nb in atom.GetNeighbors()
    )


def _is_activated_carboxylic_acid(mol: Chem.Mol, c_idx: int) -> bool:
    """Return True when carboxylic acid carbonyl ``c_idx`` has aryl/alpha/beta activation."""
    alpha_nbrs = [nb for nb in mol.GetAtomWithIdx(c_idx).GetNeighbors() if nb.GetAtomicNum() != 8]
    if not alpha_nbrs:
        return False
    a_alpha = alpha_nbrs[0]
    if a_alpha.GetIsAromatic() or a_alpha.GetAtomicNum() in _INDUCTIVE_HETERO_Z:
        return True
    for nb in a_alpha.GetNeighbors():
        if nb.GetIdx() == c_idx:
            continue
        if (
            nb.GetIsAromatic()
            or nb.GetAtomicNum() in _INDUCTIVE_HETERO_Z
            or _is_multi_bonded_c_ewg(mol, nb)
        ):
            return True
        for b_nb in nb.GetNeighbors():
            if b_nb.GetIdx() != a_alpha.GetIdx() and (
                b_nb.GetAtomicNum() in _INDUCTIVE_HETERO_Z or _is_multi_bonded_c_ewg(mol, b_nb)
            ):
                return True
    return False


def _is_secondary_piperazine_d3_partner(
    rw: Chem.RWMol, idx: int, protonated: set[int], dmat: Any, atom_rings: list[set[int]]
) -> bool:
    """Allow d==3 second protonation strictly on secondary piperazine rings without beta-EWGs."""
    atom = rw.GetAtomWithIdx(idx)
    close = [p for p in protonated if float(dmat[idx][p]) <= 3.0]
    if (
        atom.GetDegree() != 2
        or atom.GetIsAromatic()
        or len(close) != 1
        or float(dmat[idx][close[0]]) != 3.0
    ):
        return False
    p_idx = close[0]
    partner = rw.GetAtomWithIdx(p_idx)
    if partner.GetAtomicNum() != 7 or partner.GetDegree() != 2 or partner.GetIsAromatic():
        return False
    in_ppz = any(
        len(r) == 6
        and idx in r
        and p_idx in r
        and all(
            rw.GetAtomWithIdx(a).GetAtomicNum() == 6 and not rw.GetAtomWithIdx(a).GetIsAromatic()
            for a in r
            if a not in (idx, p_idx)
        )
        for r in atom_rings
    )
    if not in_ppz:
        return False
    for a in rw.GetAtoms():
        ai = a.GetIdx()
        if ai in (idx, p_idx) or float(dmat[idx][ai]) > 3.0:
            continue
        if a.GetAtomicNum() in (8, 9, 16, 17, 35, 53) or _is_multi_bonded_c_ewg(rw, a):
            return False
    return True


def _collect_ewg_and_amide_atoms(rw: Chem.RWMol, *, include_br: bool) -> tuple[set[int], set[int]]:
    """Precompute EWG atoms (optionally including Br Z=35) and carboxamide carbonyl carbons."""
    hal_z = _HALOGEN_EWG_Z_V2 if include_br else _HALOGEN_EWG_Z_V1
    ewg_atoms: set[int] = set()
    amide_c_atoms: set[int] = set()
    for atom in rw.GetAtoms():
        z, ai = atom.GetAtomicNum(), atom.GetIdx()
        is_sulf = z == 16 and any(
            nb.GetAtomicNum() == 8
            and rw.GetBondBetweenAtoms(ai, nb.GetIdx()).GetBondTypeAsDouble() >= 2.0
            for nb in atom.GetNeighbors()
        )
        if (z == 7 and atom.GetFormalCharge() == 1) or z in hal_z or is_sulf:
            ewg_atoms.add(ai)
        elif z == 6:
            has_db_o, has_n, has_f = False, False, False
            for nb in atom.GetNeighbors():
                bt = rw.GetBondBetweenAtoms(ai, nb.GetIdx()).GetBondTypeAsDouble()
                if nb.GetAtomicNum() == 9:
                    has_f = True
                elif nb.GetAtomicNum() == 8 and bt >= 2.0:
                    has_db_o = True
                elif nb.GetAtomicNum() == 7:
                    if bt >= 2.0:
                        ewg_atoms.add(ai)
                    else:
                        has_n = True
            if has_f or has_db_o:
                ewg_atoms.add(ai)
            if has_db_o and has_n and not has_f:
                amide_c_atoms.add(ai)
    return ewg_atoms, amide_c_atoms


def protonate_ligand_ph48(
    smiles: str,
    *,
    v2_ph48: bool = False,
    neutralize_all_carboxylates: bool = True,
) -> tuple[Chem.Mol, int, str]:
    """Deterministically protonate a ligand SMILES for ZIKV NS2B-NS3 soaking at pH 4.8.

    Physical organic notes:
      - Net apparent pKa shift in the ZIKV soak (20% DMSO, ``I ~ 0.68 M``) is ``+0.32 to +0.44``
        log units (NOT ``+1.0``).
      - Secondary piperazine has aqueous ``pKa2 = 5.35`` (Khalili et al. 2009), so both nitrogens
        protonate at pH 4.8 under ``v2_ph48=True``; default ``v2_ph48=False`` retains frozen
        monoprotonation for release / telemetry compatibility.
      - Default ``neutralize_all_carboxylates=True`` yields neutral ``COOH``; setting ``False``
        under ``v2_ph48=True`` idempotently deprotonates activated acids from ``COOH`` or ``COO-``.
    """
    mol_in = Chem.MolFromSmiles(smiles)
    if mol_in is None:
        raise ValueError(f"Invalid SMILES passed to protonate_ligand_ph48: {smiles!r}")
    rw = Chem.RWMol(Chem.RemoveHs(mol_in))

    for match in rw.GetSubstructMatches(_PAT_CO2_MINUS):
        a_o, c_idx = rw.GetAtomWithIdx(match[0]), int(match[1])
        if neutralize_all_carboxylates or not (
            v2_ph48 and _is_activated_carboxylic_acid(rw, c_idx)
        ):
            a_o.SetFormalCharge(0)
            a_o.SetNumExplicitHs(0)
            a_o.SetNoImplicit(False)
            a_o.UpdatePropertyCache()
    if v2_ph48 and not neutralize_all_carboxylates:
        for match in rw.GetSubstructMatches(_PAT_COOH_NEUT):
            a_o, c_idx = rw.GetAtomWithIdx(match[0]), int(match[1])
            if _is_activated_carboxylic_acid(rw, c_idx):
                a_o.SetFormalCharge(-1)
                a_o.SetNumExplicitHs(0)
                a_o.SetNoImplicit(True)
                a_o.UpdatePropertyCache()

    dmat = Chem.GetDistanceMatrix(rw)
    protonated: set[int] = {
        a.GetIdx()
        for a in rw.GetAtoms()
        if a.GetFormalCharge() > 0
        and not (
            a.GetAtomicNum() == 7
            and any(nb.GetAtomicNum() == 8 and nb.GetFormalCharge() < 0 for nb in a.GetNeighbors())
        )
    }

    def _protonate_atom(idx: int, *, aromatic_n: bool = False) -> None:
        atom = rw.GetAtomWithIdx(idx)
        atom.SetFormalCharge(1)
        if aromatic_n:
            atom.SetNumExplicitHs(atom.GetNumExplicitHs() + 1)
        else:
            atom.SetNumExplicitHs(0)
            atom.SetNoImplicit(False)
        atom.UpdatePropertyCache()
        protonated.add(idx)

    atom_rings = [set(r) for r in rw.GetRingInfo().AtomRings()]

    # 2. Strongest bases: guanidines and amidines
    for pat in (_PAT_GUANIDINE, _PAT_AMIDINE):
        for match in rw.GetSubstructMatches(pat):
            idx = match[0]
            if rw.GetAtomWithIdx(idx).GetFormalCharge() == 0 and all(
                dmat[idx][p] > 3 for p in protonated
            ):
                _protonate_atom(idx)

    # 3. Basic sp3 aliphatic amines (with v2 secondary piperazine d==3 exception)
    cand_amines = sorted(
        {m[0] for m in rw.GetSubstructMatches(_PAT_ALIPH_AMINE)},
        key=lambda i: ({2: 0, 1: 1, 3: 2}.get(rw.GetAtomWithIdx(i).GetDegree(), 3), i),
    )
    for idx in cand_amines:
        if rw.GetAtomWithIdx(idx).GetFormalCharge() != 0:
            continue
        if any(dmat[idx][p] <= 3 for p in protonated) and not (
            v2_ph48 and _is_secondary_piperazine_d3_partner(rw, idx, protonated, dmat, atom_rings)
        ):
            continue
        _protonate_atom(idx)

    ewg_atoms, amide_c_atoms = _collect_ewg_and_amide_atoms(rw, include_br=v2_ph48)

    # 3b. Resonant 2-/4-aminopyridines & v2 para-N1 4-aminopyrimidines/quinazolines
    para_4_ns = {m[0] for m in rw.GetSubstructMatches(_PAT_4_AMINOPYRIDINE_GEN)}
    amino_24_ns = {m[0] for m in rw.GetSubstructMatches(_PAT_2_AMINOPYRIDINE)} | para_4_ns
    for idx in sorted(amino_24_ns):
        if rw.GetAtomWithIdx(idx).GetFormalCharge() != 0 or any(
            dmat[idx][p] <= 3 for p in protonated
        ):
            continue
        six_rings = [r for r in atom_rings if idx in r and len(r) == 6]
        if not six_rings:
            continue
        ring_atoms = six_rings[0]
        n_ring_n = sum(1 for ra in ring_atoms if rw.GetAtomWithIdx(ra).GetAtomicNum() == 7)
        ring_ext_ewgs = _ext_ewgs(rw, ring_atoms, ring_atoms, ewg_atoms)
        if n_ring_n == 1:
            if not any(rw.GetAtomWithIdx(e).GetAtomicNum() not in (9, 17) for e in ring_ext_ewgs):
                _protonate_atom(idx, aromatic_n=True)
        elif v2_ph48 and n_ring_n == 2 and idx in para_4_ns:
            # Para-N1 on 4-aminopyrimidines/quinazolines (exclude purines/adenine & halo rings)
            fused_5_n = any(
                len(fr) == 5
                and len(fr & ring_atoms) >= 2
                and any(rw.GetAtomWithIdx(a).GetAtomicNum() == 7 for a in fr)
                for fr in atom_rings
                if fr != ring_atoms
            )
            if not fused_5_n and not ring_ext_ewgs and all(dmat[idx][p] > 5 for p in protonated):
                _protonate_atom(idx, aromatic_n=True)

    # 4. Imidazoles & benzimidazoles (basic pyridine-like ring nitrogen)
    benz_ns = {m[0] for m in rw.GetSubstructMatches(_PAT_BENZIMIDAZOLE)}
    for match in rw.GetSubstructMatches(_PAT_IMIDAZOLE):
        idx, n3_idx, ring_atoms = match[0], match[2], set(match)
        if rw.GetAtomWithIdx(idx).GetFormalCharge() != 0 or any(
            dmat[idx][p] <= 3 for p in protonated
        ):
            continue
        fused_rings = [r for r in atom_rings if r != ring_atoms and len(r & ring_atoms) >= 2]
        fused_sys = set(ring_atoms).union(*fused_rings) if fused_rings else set(ring_atoms)
        has_fused_n = any(
            rw.GetAtomWithIdx(a).GetAtomicNum() == 7 and rw.GetAtomWithIdx(a).GetIsAromatic()
            for a in (fused_sys - ring_atoms)
        )
        has_bridge_n = any(
            rw.GetAtomWithIdx(a).GetAtomicNum() == 7 and any(a in fr for fr in fused_rings)
            for a in ring_atoms
        )
        if has_fused_n or has_bridge_n:
            continue
        if v2_ph48:
            beta_ewg_n1 = any(
                sub.GetIdx() not in fused_sys
                and (
                    sub.GetIdx() in ewg_atoms
                    or any(
                        snb.GetIdx() != n3_idx and snb.GetIdx() in ewg_atoms
                        for snb in sub.GetNeighbors()
                    )
                )
                for sub in rw.GetAtomWithIdx(n3_idx).GetNeighbors()
            )
            benz_ewgs = _ext_ewgs(rw, fused_sys - ring_atoms, fused_sys, ewg_atoms)
            if beta_ewg_n1 or _ext_ewgs(rw, ring_atoms, fused_sys, ewg_atoms):
                continue
            if benz_ewgs and not (len(benz_ewgs) == 1 and benz_ewgs <= amide_c_atoms):
                continue
            if (idx in benz_ns or bool(fused_rings)) and any(dmat[idx][p] <= 5 for p in protonated):
                continue
        elif _ext_ewgs(rw, fused_sys, fused_sys, ewg_atoms) or (
            (idx in benz_ns or bool(fused_rings)) and protonated
        ):
            continue
        _protonate_atom(idx, aromatic_n=True)

    # 4b. v2 3-aminopyridines (after imidazoles so #327 stays +1; #362/7H1U/7I1V flip 0->+1)
    if v2_ph48 and not protonated:
        for idx in sorted({m[0] for m in rw.GetSubstructMatches(_PAT_3_AMINOPYRIDINE)}):
            if rw.GetAtomWithIdx(idx).GetFormalCharge() != 0 or protonated:
                break
            six_rings = [r for r in atom_rings if idx in r and len(r) == 6]
            if six_rings and not _ext_ewgs(rw, six_rings[0], six_rings[0], ewg_atoms):
                _protonate_atom(idx, aromatic_n=True)

    out = rw.GetMol()
    Chem.SanitizeMol(out)
    Chem.AssignStereochemistry(out, cleanIt=True, force=True)
    smi_out = str(Chem.MolToSmiles(out, isomericSmiles=True, canonical=True))
    return out, int(Chem.GetFormalCharge(out)), smi_out


def flag_special_chemotypes(smiles: str) -> dict[str, Any]:
    """Identify reactive, covalent, acidic, halogen, basic, and stereochemical motifs."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES passed to flag_special_chemotypes: {smiles!r}")
    hits: dict[str, bool] = {
        name: bool(mol.HasSubstructMatch(pat)) for name, pat in _CHEMOTYPE_SMARTS.items()
    }
    chem_any: Any = Chem
    n_stereo = len(
        chem_any.FindMolChiralCenters(mol, includeUnassigned=False, useLegacyImplementation=False)
    )
    active_flags = [k for k, v in hits.items() if v]
    if n_stereo > 0:
        active_flags.append("defined_stereocenters")
    return {
        **hits,
        "alpha_ketoamide_or_isatin": hits["alpha_ketoamide"] or hits["isatin"],
        "defined_stereocenters": n_stereo,
        "has_defined_stereocenters": n_stereo > 0,
        "flags": active_flags,
    }


__all__ = [
    "_CHEMOTYPE_SMARTS",
    "_TIP3P_OH",
    "_WATER_H1_OFFSETS",
    "_WATER_H2_OFFSETS",
    "_build_water_lone_pair_vectors",
    "_build_water_rotation_grid",
    "flag_special_chemotypes",
    "optimize_water_hydrogens",
    "protonate_ligand_ph48",
    "write_clean_pdbqt_from_amber",
]
