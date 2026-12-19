# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Shared crystallographic altloc/unit helpers and IUPAC-2013 stereo classification."""

from __future__ import annotations

from typing import Any

import gemmi
import numpy as np
from numpy.typing import NDArray
from rdkit import Chem

from scienting.openbind1 import scoring
from scienting.openbind1._resonance_core import (
    DEFAULT_MAX_AUTOMORPHISM_MATCHES,
    _resonance_symmetrize_mol,
)
from scienting.openbind1.postmortem.types import PostmortemError
from scienting.openbind1.structure_analysis import alignment as sa_align
from scienting.openbind1.structure_analysis import types as sa_types

FloatArray = NDArray[np.float64]


def dominant_ligand_altloc(residue: gemmi.Residue) -> str | None:
    """Return highest-occupancy non-empty heavy-atom altloc on ``residue``."""
    alt_occs: dict[str, list[float]] = {}
    for atom in residue:
        if atom.element.name.upper() in ("H", "D"):
            continue
        alt = "" if atom.altloc == "\x00" else atom.altloc.strip().upper()
        if alt:
            alt_occs.setdefault(alt, []).append(float(atom.occ))
    if not alt_occs:
        return None
    return min(alt_occs, key=lambda a: (-float(np.mean(alt_occs[a])), a != "A", a))


def select_orthosteric_unit(units: list[dict[str, Any]], lig_xyz: FloatArray) -> dict[str, Any]:
    """Select the protease unit closest to ``lig_xyz`` by S1 quartet first (matching scoring.py)."""
    ns3_0 = sa_types.CANONICAL_NS3_RANGE[0]
    _cd = scoring._chain_min_dist_to_points

    def _key(u: dict[str, Any]) -> tuple[float, float]:
        q_res = [u["m_b"][rn - ns3_0] for rn in (51, 129, 135, 161) if (rn - ns3_0) in u["m_b"]]
        d_q = _cd(q_res, lig_xyz) if q_res else float("inf")
        d_all = _cd([*u["m_a"].values(), *u["m_b"].values()], lig_xyz)
        return (d_q, d_all)

    return min(units, key=_key)


def build_dominant_residue(
    res: gemmi.Residue,
    res_name: str,
    *,
    preferred_altloc: str | None = None,
    first_atom_only: bool = False,
) -> gemmi.Residue | None:
    """Rebuild ``res`` containing only single-conformer dominant heavy atoms."""
    amap = sa_align.select_best_altloc_heavy_atoms(res, preferred_altloc=preferred_altloc)
    if not amap:
        return None
    new_res = gemmi.Residue()
    new_res.name, new_res.seqid = res_name, res.seqid
    items = [next(iter(amap.items()))] if first_atom_only else list(amap.items())
    for aname, (xyz, elem, b_iso, occ) in items:
        at = gemmi.Atom()
        at.name, at.element = aname, gemmi.Element(elem)
        at.pos = gemmi.Position(float(xyz[0]), float(xyz[1]), float(xyz[2]))
        at.b_iso, at.occ = float(b_iso), float(occ)
        new_res.add_atom(at)
    return new_res


def nonchiral_matches(
    query: Chem.Mol, target: Chem.Mol, *, max_matches: int = DEFAULT_MAX_AUTOMORPHISM_MATCHES
) -> tuple[tuple[int, ...], ...]:
    """Return resonance-symmetrized non-chiral graph matches of ``query`` onto ``target``."""
    for neutralize in (False, True):
        try:
            q_m = scoring._neutralize_protonation_heavy(query) if neutralize else query
            t_m = scoring._neutralize_protonation_heavy(target) if neutralize else target
            q_s, t_s = _resonance_symmetrize_mol(q_m), _resonance_symmetrize_mol(t_m)
        except (ValueError, RuntimeError):
            return ()
        if q_s.GetNumAtoms() != t_s.GetNumAtoms():
            return ()
        if raw := t_s.GetSubstructMatches(
            q_s, uniquify=False, useChirality=False, maxMatches=max_matches
        ):
            if len(raw) >= max_matches:
                raise PostmortemError(f"Non-chiral automorphism count hit ceiling ({max_matches})")
            return tuple(tuple(int(i) for i in m) for m in raw)
    return ()


def _mapped_cip_str(
    inp_c: list[tuple[int, str]],
    target_c: list[tuple[int, str]],
    matches: tuple[tuple[int, ...], ...],
) -> str:
    """Format target CIP labels aligned to input-SMILES atom indices when a match exists."""
    tmap = dict(target_c)
    if not matches or not inp_c:
        return ";".join(f"{i}:{lb}" for i, lb in sorted(target_c))
    best_m = min(
        matches,
        key=lambda m: (
            sum(1 for i, lb in inp_c if tmap.get(m[i]) != lb),
            sum(1 for i, _ in inp_c if tmap.get(m[i]) is None),
        ),
    )
    return ";".join(f"{i}:{tmap.get(best_m[i], 'NONE')}" for i, _ in sorted(inp_c))


def classify_stereo(
    inp_mol: Chem.Mol, ref_h: Chem.Mol, pred_h: Chem.Mol, inp_vs_ref: tuple[tuple[int, ...], ...]
) -> tuple[bool, str, str, str, str]:
    """Compare input, predicted, and crystal IUPAC-2013 CIP centers in canonical input indexing."""
    find_c: Any = Chem.FindMolChiralCenters
    inp_c: list[tuple[int, str]] = list(
        find_c(inp_mol, includeUnassigned=False, useLegacyImplementation=False)
    )
    pred_c: list[tuple[int, str]] = list(
        find_c(pred_h, includeUnassigned=False, useLegacyImplementation=False)
    )
    ref_c: list[tuple[int, str]] = list(
        find_c(ref_h, includeUnassigned=False, useLegacyImplementation=False)
    )
    m_ref, m_pred = nonchiral_matches(inp_mol, ref_h), nonchiral_matches(inp_mol, pred_h)
    inp_s = ";".join(f"{i}:{lb}" for i, lb in sorted(inp_c))
    pred_s = _mapped_cip_str(inp_c, pred_c, m_pred)
    ref_s = _mapped_cip_str(inp_c, ref_c, m_ref)
    if inp_vs_ref:
        return True, "none", inp_s, pred_s, ref_s
    if not inp_c:
        return False, "cis_trans_ring_inversion", inp_s, pred_s, ref_s
    rmap = dict(ref_c)
    if m_ref:
        _, n_flat, n_inv = min(
            (
                (
                    inv := sum(
                        1 for i, lb in inp_c if (got := rmap.get(m[i])) is not None and got != lb
                    )
                )
                + (flt := sum(1 for i, _ in inp_c if rmap.get(m[i]) is None)),
                flt,
                inv,
            )
            for m in m_ref
        )
    else:
        n_inv = sum(1 for i, lb in inp_c if (got := rmap.get(i)) is not None and got != lb)
        n_flat = sum(1 for i, _ in inp_c if rmap.get(i) is None)
    if n_inv == 0 and n_flat == 0:
        return False, "cis_trans_ring_inversion", inp_s, pred_s, ref_s
    if n_inv == 0:
        return False, "flattened_stereocenter", inp_s, pred_s, ref_s
    if n_flat > 0:
        return False, "mixed_inversion_and_flattened", inp_s, pred_s, ref_s
    # Mirror reflection inverts every true chiral center (R<->S) while leaving pseudoasymmetric
    # centers (r/s) invariant; flipping only r/s centers is a cis/trans ring diastereomer.
    has_rs = any(lb in ("R", "S") for _, lb in inp_c)
    if not has_rs:
        return False, "cis_trans_ring_inversion", inp_s, pred_s, ref_s

    def _opp(lb: str) -> str:
        return "S" if lb == "R" else "R"

    if m_ref:
        is_enant = any(
            all(
                (rmap.get(m[i]) == _opp(lb) if lb in ("R", "S") else rmap.get(m[i]) == lb)
                for i, lb in inp_c
            )
            for m in m_ref
        )
    else:
        is_enant = all(
            (rmap.get(i) == _opp(lb) if lb in ("R", "S") else rmap.get(i) == lb) for i, lb in inp_c
        )
    kind = "enantiomer_inversion" if is_enant else "diastereomer_inversion"
    return False, kind, inp_s, pred_s, ref_s
