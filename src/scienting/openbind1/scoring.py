# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Challenge-aligned evaluation metrics: BiSyRMSD, lDDT-PLI, and PoseBusters (28 cols/27 checks)."""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gemmi
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

from scienting.openbind1._resonance_core import enumerate_resonance_automorphisms
from scienting.openbind1.triage import _load_structure

LDDT_THRESHOLDS: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0)
LDDT_INCLUSION_RADIUS: float = 6.0
LDDT_LP_INCLUSION_RADIUS: float = 15.0
# Conserved NS3 S1/catalytic quartet residues (His51, Asp129, Ser135, Tyr161) used to
# disambiguate the orthosteric S1 site in multi-dimer ASUs and dual-copy ligand crystals.
_S1_QUARTET_RESSEQS: frozenset[int] = frozenset({51, 129, 135, 161})

# Chemically equivalent symmetric sidechain atom swaps (std residue -> coupled swap pairs).
# For PHE/TYR, a 180-deg chi2 ring flip swaps BOTH (CD1<->CD2) and (CE1<->CE2) simultaneously.
_SYMMETRIC_SIDECHAIN_SWAPS: dict[str, tuple[tuple[str, str], ...]] = {
    "TYR": (("CD1", "CD2"), ("CE1", "CE2")),
    "PHE": (("CD1", "CD2"), ("CE1", "CE2")),
    "ASP": (("OD1", "OD2"),),
    "GLU": (("OE1", "OE2"),),
    "ARG": (("NH1", "NH2"),),
    "VAL": (("CG1", "CG2"),),
    "LEU": (("CD1", "CD2"),),
}


@dataclass(frozen=True)
class PoseScore:
    """Challenge-aligned score for one predicted protein-ligand complex."""

    bisy_rmsd: float
    lddt_pli: float
    pb_all_pass: bool
    pb_n_failed: int
    pb_failed_checks: str
    success: bool
    lddt_lp: float | None = None


def extract_ligand_mol_from_structure(
    st: gemmi.Structure,
    comp_id: str,
    smiles: str,
    auth_seq_id: str | None = None,
) -> tuple[Chem.Mol, np.ndarray]:
    """Extract a bond-order-assigned RDKit Mol (heavy atoms) and Nx3 coords from a structure.

    When multiple matching copies of ``comp_id`` exist in model 0 (e.g. dual-copy crystals such as
    7IAX with a non-S1 surface decoy B:201 and orthosteric S1 copy D:201), selects the copy closest
    to any NS3 chain's conserved S1 quartet (resseq in ``{51, 129, 135, 161}``).
    """
    candidates: list[gemmi.Residue] = []
    for ch in st[0]:
        for r in ch:
            if r.name.upper() != comp_id.upper():
                continue
            if auth_seq_id is not None and str(r.seqid.num) != str(auth_seq_id):
                continue
            candidates.append(r)
    if not candidates:
        msg = f"Ligand {comp_id} (seq={auth_seq_id}) not found in structure {st.name}"
        raise ValueError(msg)

    if len(candidates) == 1:
        lig_res = candidates[0]
    else:
        s1_pts = _all_ns3_s1_quartet_coords(st[0])
        if len(s1_pts) > 0:
            lig_res = min(candidates, key=lambda r: _chain_min_dist_to_points([r], s1_pts))
        else:
            lig_res = candidates[0]

    lig_st = gemmi.Structure()
    lm = gemmi.Model(1)
    lc = gemmi.Chain("C")
    lc.add_residue(lig_res.clone())
    lm.add_chain(lc)
    lig_st.add_model(lm)
    # Strip altlocs and explicit hydrogens (and deuterium) BEFORE PDB export: RDKit's
    # MolFromPDBBlock(..., sanitize=False, removeHs=True) does NOT strip H when sanitize=False.
    lig_st.remove_alternative_conformations()
    lig_st.remove_hydrogens()
    exact_heavy_atoms: list[tuple[str, float, float, float]] = [
        (a.element.name.upper(), float(a.pos.x), float(a.pos.y), float(a.pos.z))
        for a in lig_st[0][0][0]
        if a.element.name.upper() not in ("H", "D")
    ]
    pdb_block = lig_st.make_pdb_string()

    raw_mol = Chem.MolFromPDBBlock(pdb_block, sanitize=False, removeHs=True)
    tmpl_raw = Chem.MolFromSmiles(smiles)
    if raw_mol is None or tmpl_raw is None:
        msg = f"Failed to parse RDKit ligand {comp_id}"
        raise ValueError(msg)
    # Restore exact float64 gemmi.Position coordinates (eliminates %8.3f PDB text rounding)
    # only when heavy-atom count and per-index element symbols match 1:1.
    if raw_mol.GetNumAtoms() == len(exact_heavy_atoms) and all(
        raw_mol.GetAtomWithIdx(i).GetSymbol().upper() == exact_heavy_atoms[i][0]
        for i in range(len(exact_heavy_atoms))
    ):
        raw_conf = raw_mol.GetConformer()
        for i, (_sym, px, py, pz) in enumerate(exact_heavy_atoms):
            raw_conf.SetAtomPosition(i, (px, py, pz))
    tmpl = Chem.RemoveAllHs(tmpl_raw)

    assign_bo: Any = AllChem.AssignBondOrdersFromTemplate
    mol_bo = assign_bo(tmpl, raw_mol)
    Chem.SanitizeMol(mol_bo)
    mol_bo = Chem.RemoveAllHs(mol_bo)
    Chem.AssignStereochemistryFrom3D(mol_bo, replaceExistingTags=True)
    conf = mol_bo.GetConformer()
    coords = np.array(
        [
            [conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z]
            for i in range(mol_bo.GetNumAtoms())
        ],
        dtype=float,
    )
    return mol_bo, coords


_AMBER_AA_MAP: dict[str, str] = {
    "HIP": "HIS",
    "HIE": "HIS",
    "HID": "HIS",
    "CYX": "CYS",
    "ASH": "ASP",
    "GLH": "GLU",
    "CYM": "CYS",
    "LYN": "LYS",
}


def _std_aa_name(rname: str) -> str:
    return _AMBER_AA_MAP.get(rname.upper(), rname.upper())


def _is_aa(r: gemmi.Residue) -> bool:
    return bool(gemmi.find_tabulated_residue(_std_aa_name(r.name)).is_amino_acid())


def _chain_min_dist_to_points(
    residues: list[gemmi.Residue],
    pts: np.ndarray,
) -> float:
    """Return minimum heavy-atom Euclidean distance from a residue list to Nx3 points."""
    coords: list[list[float]] = []
    for r in residues:
        for a in r.first_conformer():
            if a.element.name not in ("H", "D"):
                coords.append([a.pos.x, a.pos.y, a.pos.z])
    if not coords or len(pts) == 0:
        return float("inf")
    arr = np.asarray(coords, dtype=np.float64)
    dmat = np.linalg.norm(arr[:, None, :] - pts[None, :, :], axis=2)
    return float(np.min(dmat))


def _chain_heavy_coords(residues: list[gemmi.Residue]) -> np.ndarray:
    coords: list[list[float]] = []
    for r in residues:
        for a in r.first_conformer():
            if a.element.name not in ("H", "D"):
                coords.append([a.pos.x, a.pos.y, a.pos.z])
    if not coords:
        return np.empty((0, 3), dtype=np.float64)
    return np.asarray(coords, dtype=np.float64)


def _s1_quartet_residues(residues: list[gemmi.Residue]) -> list[gemmi.Residue]:
    return [
        r for r in residues if r.seqid.num is not None and int(r.seqid.num) in _S1_QUARTET_RESSEQS
    ]


def _s1_quartet_min_dist(residues: list[gemmi.Residue], pts: np.ndarray) -> float:
    """Return min heavy-atom distance from conserved NS3 S1 quartet {51,129,135,161} to pts.

    Falls back to whole-chain minimum distance if none of the quartet resseqs exist in ``residues``.
    """
    quartet = _s1_quartet_residues(residues)
    return _chain_min_dist_to_points(quartet if quartet else residues, pts)


def _all_ns3_s1_quartet_coords(model: gemmi.Model) -> np.ndarray:
    """Return heavy-atom coords of the S1 quartet {51,129,135,161} across all NS3 chains."""
    quartet_res: list[gemmi.Residue] = []
    fallback_res: list[gemmi.Residue] = []
    for ch in model:
        aas = [r for r in ch if _is_aa(r)]
        if len(aas) >= 100:
            quartet_res.extend(_s1_quartet_residues(aas))
            fallback_res.extend(aas)
    return _chain_heavy_coords(quartet_res if quartet_res else fallback_res)


def _get_polymer_residue_lists(
    model: gemmi.Model,
    ref_lig_coords: np.ndarray | None = None,
) -> tuple[list[gemmi.Residue], list[gemmi.Residue]]:
    """Return (ns2b_residues, ns3_residues) for the active 1:1 heterodimer (Amber-name safe).

    Handles:
    - Standard 2-chain heterodimers (A/B, C/D, AAA/BBB): shorter chain = NS2B, longer = NS3.
    - Multi-dimer ASUs (e.g., 4-chain P43212 A/B + C/D or 8-chain 5GPI): selects the NS3 chain
      (len >= 100) whose conserved S1 quartet (resseq in {51, 129, 135, 161}; fallback whole-chain)
      is closest to ``ref_lig_coords`` (or first NS3 chain if None) and pairs it with the NS2B
      chain (25 <= len < 100) having the shortest inter-chain contact to that NS3 chain.
    - Legacy single-chain tleap PDBs: splits on a backbone peptide-bond break (>4.0 A C-N).
    """
    poly_lists: list[list[gemmi.Residue]] = []
    for ch in model:
        aas = [r for r in ch if _is_aa(r)]
        if len(aas) >= 25:
            poly_lists.append(aas)

    if len(poly_lists) == 2:
        poly_lists.sort(key=len)
        return poly_lists[0], poly_lists[1]

    if len(poly_lists) > 2:
        long_chains = [p for p in poly_lists if len(p) >= 100]
        short_chains = [p for p in poly_lists if len(p) < 100]
        if long_chains and short_chains:
            if ref_lig_coords is not None and len(ref_lig_coords) > 0:
                best_ns3 = min(
                    long_chains,
                    key=lambda p: (
                        _s1_quartet_min_dist(p, ref_lig_coords),
                        _chain_min_dist_to_points(p, ref_lig_coords),
                    ),
                )
            else:
                best_ns3 = long_chains[0]
            ns3_pts = _chain_heavy_coords(best_ns3)
            # Pair NS3 with its physically bound NS2B cofactor (shortest heavy-atom contact,
            # breaking ties by distance to ref_lig_coords if available).
            if ref_lig_coords is not None and len(ref_lig_coords) > 0:
                best_ns2b = min(
                    short_chains,
                    key=lambda p: (
                        round(_chain_min_dist_to_points(p, ns3_pts), 2),
                        _chain_min_dist_to_points(p, ref_lig_coords),
                    ),
                )
            else:
                best_ns2b = min(
                    short_chains,
                    key=lambda p: _chain_min_dist_to_points(p, ns3_pts),
                )
            return best_ns2b, best_ns3
        # Fallback if chain lengths don't split cleanly at 100 aa
        poly_lists.sort(key=len)
        return poly_lists[0], poly_lists[-1]

    if len(poly_lists) == 1:
        aas = poly_lists[0]
        # Detect chain break (e.g. TER between NS2B and NS3 in chain-stripped tleap PDBs)
        best_break_idx: int | None = None
        best_break_dist = 4.0
        for i in range(len(aas) - 1):
            r1, r2 = aas[i], aas[i + 1]
            if "C" in r1 and "N" in r2:
                d = r1["C"][0].pos.dist(r2["N"][0].pos)
                if d > best_break_dist and (i + 1) >= 25 and (len(aas) - (i + 1)) >= 25:
                    best_break_dist = d
                    best_break_idx = i + 1
        if best_break_idx is not None:
            seg1 = aas[:best_break_idx]
            seg2 = aas[best_break_idx:]
            return (seg1, seg2) if len(seg1) <= len(seg2) else (seg2, seg1)
        return [], aas

    return [], []


def extract_active_heterodimer(
    st: gemmi.Structure,
    ref_lig_coords: np.ndarray | None = None,
) -> gemmi.Structure:
    """Return a clean 1:1 heterodimer Structure with canonical chain IDs ('A'=NS2B, 'B'=NS3)."""
    ns2b, ns3 = _get_polymer_residue_lists(st[0], ref_lig_coords=ref_lig_coords)
    out = gemmi.Structure()
    out.name = st.name
    m = gemmi.Model(1)
    if ns2b:
        ch_a = gemmi.Chain("A")
        for r in ns2b:
            ch_a.add_residue(r.clone())
        m.add_chain(ch_a)
    if ns3:
        ch_b = gemmi.Chain("B")
        for r in ns3:
            ch_b.add_residue(r.clone())
        m.add_chain(ch_b)
    out.add_model(m)
    return out


def _align_single_chain(
    ref_aa: list[gemmi.Residue],
    pred_aa: list[gemmi.Residue],
    *,
    allow_mutations: bool = False,
) -> list[tuple[gemmi.Residue, gemmi.Residue]]:
    """Align one reference polymer residue list to one predicted polymer residue list."""
    if not ref_aa or not pred_aa:
        return []
    ref_seq = gemmi.one_letter_code([_std_aa_name(r.name) for r in ref_aa])
    pred_seq = gemmi.one_letter_code([_std_aa_name(r.name) for r in pred_aa])
    aln = gemmi.align_string_sequences(list(ref_seq), list(pred_seq), [])
    lines = aln.formatted(ref_seq, pred_seq).splitlines()
    f_ref, f_pred = lines[0], lines[2]
    pairs: list[tuple[gemmi.Residue, gemmi.Residue]] = []
    ri, pi = 0, 0
    for cr, cp in zip(f_ref, f_pred, strict=False):
        if cr != "-" and cp != "-" and (allow_mutations or cr == cp):
            pairs.append((ref_aa[ri], pred_aa[pi]))
        if cr != "-":
            ri += 1
        if cp != "-":
            pi += 1
    return pairs


def _align_residue_pairs(
    ref_st: gemmi.Structure,
    pred_st: gemmi.Structure,
    *,
    ref_lig_coords: np.ndarray | None = None,
    pred_lig_coords: np.ndarray | None = None,
    allow_mutations: bool = False,
) -> list[tuple[gemmi.Residue, gemmi.Residue]]:
    """Sequence-align NS2B to NS2B (Chain A) and NS3 to NS3 (Chain B) separately.

    Prevents terminal residues of one chain from spuriously aligning across chains, and uses
    ``ref_lig_coords`` / ``pred_lig_coords`` to select the active heterodimer in multi-dimer ASUs.
    """
    ref_ns2b, ref_ns3 = _get_polymer_residue_lists(ref_st[0], ref_lig_coords=ref_lig_coords)
    pred_ns2b, pred_ns3 = _get_polymer_residue_lists(pred_st[0], ref_lig_coords=pred_lig_coords)

    pairs: list[tuple[gemmi.Residue, gemmi.Residue]] = []
    if pred_ns2b and pred_ns3:
        # Strict per-chain alignment: Chain A (NS2B) <-> Chain A, Chain B (NS3) <-> Chain B
        pairs.extend(_align_single_chain(ref_ns2b, pred_ns2b, allow_mutations=allow_mutations))
        pairs.extend(_align_single_chain(ref_ns3, pred_ns3, allow_mutations=allow_mutations))
    elif pred_ns3:
        # Linked single-chain construct (e.g. gZiPro): align NS3 first, then unused residues to NS2B
        ns3_pairs = _align_single_chain(ref_ns3, pred_ns3, allow_mutations=allow_mutations)
        used_pred_ids = {id(pr) for _, pr in ns3_pairs}
        remaining_pred = [r for r in pred_ns3 if id(r) not in used_pred_ids]
        ns2b_pairs = (
            _align_single_chain(ref_ns2b, remaining_pred, allow_mutations=allow_mutations)
            if ref_ns2b
            else []
        )
        pairs.extend(ns2b_pairs)
        pairs.extend(ns3_pairs)
    return pairs


def _binding_site_superpose(
    ref_st: gemmi.Structure,
    pred_st: gemmi.Structure,
    ref_lig_coords: np.ndarray,
    bs_radius: float = 4.0,
    pred_lig_coords: np.ndarray | None = None,
) -> tuple[gemmi.Transform, list[tuple[gemmi.Residue, gemmi.Residue]]]:
    """Superpose pred_st onto ref_st using sequence-aligned binding-site CA atoms."""
    pairs = _align_residue_pairs(
        ref_st,
        pred_st,
        ref_lig_coords=ref_lig_coords,
        pred_lig_coords=pred_lig_coords,
        allow_mutations=True,
    )
    ref_ca: list[gemmi.Position] = []
    pred_ca: list[gemmi.Position] = []
    all_ref_ca: list[gemmi.Position] = []
    all_pred_ca: list[gemmi.Position] = []

    for rr, pr in pairs:
        if "CA" not in rr or "CA" not in pr:
            continue
        all_ref_ca.append(rr["CA"][0].pos)
        all_pred_ca.append(pr["CA"][0].pos)
        r_pts = np.array(
            [
                [a.pos.x, a.pos.y, a.pos.z]
                for a in rr.first_conformer()
                if a.element.name not in ("H", "D")
            ],
            dtype=float,
        )
        if len(r_pts) == 0:
            continue
        dmat = np.linalg.norm(r_pts[:, None, :] - ref_lig_coords[None, :, :], axis=2)
        if float(np.min(dmat)) <= bs_radius:
            ref_ca.append(rr["CA"][0].pos)
            pred_ca.append(pr["CA"][0].pos)

    if len(ref_ca) >= 4:
        sup = gemmi.superpose_positions(ref_ca, pred_ca)
        return sup.transform, pairs
    sup = gemmi.superpose_positions(all_ref_ca, all_pred_ca)
    return sup.transform, pairs


def _neutralize_protonation_heavy(mol: Chem.Mol) -> Chem.Mol:
    """Return a heavy-atom copy with simple protomer charges normalized while preserving 3D coords.

    Preserves zwitterionic/nitro/quaternary nitrogen charges (where formal charge is required
    for valid valence) and re-assigns 3D stereochemistry so chirality matching remains exact.
    """
    m = Chem.RemoveAllHs(Chem.Mol(mol))
    rw = Chem.RWMol(m)
    for atom in rw.GetAtoms():
        z = atom.GetAtomicNum()
        chg = atom.GetFormalCharge()
        if chg == 0:
            continue
        nbr_charges = [nb.GetFormalCharge() for nb in atom.GetNeighbors()]
        if z == 7 and chg == 1:
            # Neutralize protonated amines/imines/imidazoles (total Hs >= 1; R1-05 fix),
            # while preserving nitro [N+](=O)[O-] and quaternary ammonium [N+](C)(C)(C)C.
            if -1 not in nbr_charges and atom.GetTotalNumHs() >= 1:
                atom.SetFormalCharge(0)
                atom.SetNumExplicitHs(0)
                atom.SetNoImplicit(False)
        elif z in (8, 16) and chg == -1 and 1 not in nbr_charges and atom.GetDegree() <= 1:
            # Neutralize deprotonated carboxylates/phenols/thiols, but keep nitro [O-] intact.
            atom.SetFormalCharge(0)
            atom.SetNumExplicitHs(0)
            atom.SetNoImplicit(False)
    out = rw.GetMol()
    Chem.SanitizeMol(out)
    if out.GetNumConformers() > 0:
        Chem.AssignStereochemistryFrom3D(out)
    return out


def _get_chiral_symmetry_matches(
    ref_mol: Chem.Mol,
    pred_mol: Chem.Mol,
) -> tuple[tuple[int, ...], ...]:
    """Return chirality-preserving ``Aut_res(G)`` symmetry matches of ``ref_mol`` onto ``pred_mol``.

    Uses resonance-symmetrized ``enumerate_resonance_automorphisms`` so 180-deg resonance flips on
    amidinium, guanidinium, carboxylate, nitro, sulfinate, sulfonate, and phosphonate motifs incur
    zero phantom RMSD while strictly rejecting mirror-inverted 3D stereocenters. If direct matching
    fails due to differing protonation states or mobile-H tautomers, falls back to neutralized
    ``Aut_res(G)`` and tautomer enumeration with explicit 3D stereochemistry re-assignment. Never
    falls back to silent identity-order indexing on mismatch.
    """
    ref_c = Chem.RemoveAllHs(Chem.Mol(ref_mol))
    pred_c = Chem.RemoveAllHs(Chem.Mol(pred_mol))
    if ref_c.GetNumAtoms() != pred_c.GetNumAtoms():
        return ()

    if ref_c.GetNumConformers() > 0:
        Chem.AssignStereochemistryFrom3D(ref_c, replaceExistingTags=True)
    if pred_c.GetNumConformers() > 0:
        Chem.AssignStereochemistryFrom3D(pred_c, replaceExistingTags=True)

    try:
        matches = enumerate_resonance_automorphisms(ref_c, pred_c)
    except ValueError:
        matches = ()
    if matches:
        return matches

    # Clean neutral-graph canonicalization for protonation-state differences (e.g. pH 4.8 vs 7.4)
    try:
        ref_n = _neutralize_protonation_heavy(ref_c)
        pred_n = _neutralize_protonation_heavy(pred_c)
        matches_n = enumerate_resonance_automorphisms(ref_n, pred_n)
        if matches_n:
            return matches_n
    except (ValueError, RuntimeError):
        pass

    # Tautomer-aware fallback (handles symmetric Kekule/amidine/imidazoline rings like 7H2H_A1AJ4
    # where AssignBondOrdersFromTemplate picks the opposite =N/-NH tautomer on identical 3D coords).
    # Copies pred_c's 3D conformer onto each tautomer and re-assigns 3D stereochemistry with
    # replaceExistingTags=True so true chiral inversions (enantiomers) are still strictly rejected.
    try:
        from rdkit.Chem.MolStandardize import rdMolStandardize

        te = rdMolStandardize.TautomerEnumerator()
        te.SetRemoveSp3Stereo(False)
        te.SetRemoveBondStereo(False)
        te.SetMaxTautomers(16)
        pred_conf = pred_c.GetConformer() if pred_c.GetNumConformers() > 0 else None
        for taut in te.Enumerate(pred_c):
            if taut.GetNumAtoms() != pred_c.GetNumAtoms():
                continue
            if pred_conf is not None:
                taut.RemoveAllConformers()
                taut.AddConformer(Chem.Conformer(pred_conf), assignId=True)
                Chem.AssignStereochemistryFrom3D(taut, replaceExistingTags=True)
            tm = enumerate_resonance_automorphisms(ref_c, taut)
            if tm:
                return tm
    except (ValueError, RuntimeError):
        return ()

    return ()


def compute_bisy_rmsd_and_lddt_pli(
    ref_st: gemmi.Structure,
    ref_mol: Chem.Mol,
    pred_st: gemmi.Structure,
    pred_mol: Chem.Mol,
    *,
    bs_radius: float = 4.0,
    add_mdl_contacts: bool = True,
    round_digits: int | None = 6,
) -> tuple[float, float]:
    """Compute exact binding-site superposed symmetry-corrected RMSD and lDDT-PLI.

    Matches OpenStructure >= 2.9 (verified against OST 2.12.0): when ``add_mdl_contacts=True``
    (default), evaluates the union of reference contacts (``d_ref <= 6.0 A``) and unswapped
    predicted model contacts (``d_pred <= 6.0 A``) prior to 7-AA symmetric sidechain swaps.
    """
    ref_clean = ref_st.clone()
    ref_clean.remove_alternative_conformations()
    pred_clean = pred_st.clone()
    pred_clean.remove_alternative_conformations()

    ref_h = Chem.RemoveAllHs(Chem.Mol(ref_mol))
    pred_h = Chem.RemoveAllHs(Chem.Mol(pred_mol))

    ref_conf = ref_h.GetConformer()
    ref_lig = np.array(
        [
            [
                ref_conf.GetAtomPosition(i).x,
                ref_conf.GetAtomPosition(i).y,
                ref_conf.GetAtomPosition(i).z,
            ]
            for i in range(ref_h.GetNumAtoms())
        ],
        dtype=float,
    )
    pred_conf = pred_h.GetConformer()
    pred_lig_raw = np.array(
        [
            [
                pred_conf.GetAtomPosition(i).x,
                pred_conf.GetAtomPosition(i).y,
                pred_conf.GetAtomPosition(i).z,
            ]
            for i in range(pred_h.GetNumAtoms())
        ],
        dtype=float,
    )

    if not np.all(np.isfinite(ref_lig)) or not np.all(np.isfinite(pred_lig_raw)):
        msg = "Non-finite (NaN/inf) ligand coordinates supplied to compute_bisy_rmsd_and_lddt_pli"
        raise ValueError(msg)

    tr, aligned_pairs = _binding_site_superpose(
        ref_clean, pred_clean, ref_lig, bs_radius=bs_radius, pred_lig_coords=pred_lig_raw
    )
    pred_lig = np.array(
        [
            [
                tr.apply(gemmi.Position(float(p[0]), float(p[1]), float(p[2]))).x,
                tr.apply(gemmi.Position(float(p[0]), float(p[1]), float(p[2]))).y,
                tr.apply(gemmi.Position(float(p[0]), float(p[1]), float(p[2]))).z,
            ]
            for p in pred_lig_raw
        ],
        dtype=float,
    )

    # Chirality-aware symmetry matches between ref_mol and pred_mol (no silent identity fallback)
    matches = _get_chiral_symmetry_matches(ref_h, pred_h)
    if not matches:
        return 20.0, 0.0

    # 1. BiSyRMSD: min heavy-atom RMSD across chirality-valid mappings (no 20A clamp, R1-12)
    best_rmsd = float("inf")
    for match in matches:
        mapped = pred_lig[list(match)]
        rmsd = float(np.sqrt(np.mean(np.sum((mapped - ref_lig) ** 2, axis=1))))
        if rmsd < best_rmsd:
            best_rmsd = rmsd

    # 2. lDDT-PLI: iterate over ALL reference polymer residues of the active heterodimer so
    # missing predicted receptor residues or missing heavy atoms are penalized in the denominator,
    # and evaluate chemically equivalent symmetric sidechain swaps per residue.
    ref_ns2b, ref_ns3 = _get_polymer_residue_lists(ref_clean[0], ref_lig_coords=ref_lig)
    all_ref_res = ref_ns2b + ref_ns3
    aligned_map: dict[int, gemmi.Residue] = {id(rr): pr for rr, pr in aligned_pairs}

    # Precompute per-residue contact structures:
    # Each entry holds (pred_pts_unswapped, pred_valid_unswapped,
    #                   pred_pts_swapped_or_None, pred_valid_swapped_or_None, d_ref, mask_ref)
    res_blocks: list[
        tuple[
            np.ndarray,
            np.ndarray,
            np.ndarray | None,
            np.ndarray | None,
            np.ndarray,
            np.ndarray,
        ]
    ] = []

    for rr in all_ref_res:
        heavy_atoms = [a for a in rr.first_conformer() if a.element.name not in ("H", "D")]
        if not heavy_atoms:
            continue
        r_pts = np.array([[a.pos.x, a.pos.y, a.pos.z] for a in heavy_atoms], dtype=float)
        d_ref_res = np.linalg.norm(r_pts[:, None, :] - ref_lig[None, :, :], axis=2)
        mask_ref = d_ref_res <= LDDT_INCLUSION_RADIUS
        has_ref_contact = bool(np.any(mask_ref))

        pr = aligned_map.get(id(rr))
        n_at = len(heavy_atoms)
        p_pts = np.zeros((n_at, 3), dtype=float)
        p_valid = np.zeros(n_at, dtype=bool)
        if pr is not None:
            for idx, a in enumerate(heavy_atoms):
                if a.name in pr:
                    pp = tr.apply(pr[a.name][0].pos)
                    p_pts[idx] = [pp.x, pp.y, pp.z]
                    p_valid[idx] = True

        if not has_ref_contact:
            if not add_mdl_contacts or not bool(np.any(p_valid)):
                continue
            d_pred_any = np.linalg.norm(p_pts[p_valid, None, :] - pred_lig[None, :, :], axis=2)
            if not bool(np.any(d_pred_any <= LDDT_INCLUSION_RADIUS)):
                continue

        # Check if this residue has chemically equivalent symmetric sidechain atoms
        std_name = _std_aa_name(rr.name)
        swap_pairs = _SYMMETRIC_SIDECHAIN_SWAPS.get(std_name)
        p_pts_swap: np.ndarray | None = None
        p_valid_swap: np.ndarray | None = None
        if pr is not None and swap_pairs is not None:
            swap_map: dict[str, str] = {}
            for a1, a2 in swap_pairs:
                swap_map[a1] = a2
                swap_map[a2] = a1
            # Construct swapped coords if any swappable atom is in ref or (optional) pred contact
            swap_keys = set(swap_map.keys())
            need_swap = any(
                heavy_atoms[idx].name in swap_keys and bool(np.any(mask_ref[idx]))
                for idx in range(n_at)
            )
            if not need_swap and add_mdl_contacts and bool(np.any(p_valid)):
                for idx in range(n_at):
                    if heavy_atoms[idx].name in swap_keys and p_valid[idx]:
                        d_sw_any = np.linalg.norm(pred_lig - p_pts[idx], axis=1)
                        if bool(np.any(d_sw_any <= LDDT_INCLUSION_RADIUS)):
                            need_swap = True
                            break
            if need_swap:
                p_pts_swap = np.zeros((n_at, 3), dtype=float)
                p_valid_swap = np.zeros(n_at, dtype=bool)
                for idx, a in enumerate(heavy_atoms):
                    target_name = swap_map.get(a.name, a.name)
                    if target_name in pr:
                        pp = tr.apply(pr[target_name][0].pos)
                        p_pts_swap[idx] = [pp.x, pp.y, pp.z]
                        p_valid_swap[idx] = True

        res_blocks.append((p_pts, p_valid, p_pts_swap, p_valid_swap, d_ref_res, mask_ref))

    if not res_blocks:
        return (round(best_rmsd, round_digits) if round_digits is not None else best_rmsd), 0.0

    best_lddt = 0.0
    n_thr = float(len(LDDT_THRESHOLDS))
    for match in matches:
        mapped = pred_lig[list(match)]
        total_preserved_sum = 0.0
        total_pairs = 0
        for p_pts, p_valid, p_pts_swap, p_valid_swap, d_ref_res, mask_ref in res_blocks:
            d_pred = np.linalg.norm(p_pts[:, None, :] - mapped[None, :, :], axis=2)
            # Missing receptor heavy atoms receive +inf distance -> fail all lDDT thresholds
            if not bool(np.all(p_valid)):
                d_pred = np.where(p_valid[:, None], d_pred, np.inf)
            mask_res = (
                (mask_ref | (d_pred <= LDDT_INCLUSION_RADIUS)) if add_mdl_contacts else mask_ref
            )
            n_res_pairs = int(np.sum(mask_res))
            if n_res_pairs == 0:
                continue
            total_pairs += n_res_pairs
            diffs = np.abs(d_pred[mask_res] - d_ref_res[mask_res])
            best_res_hits = sum(float(np.sum(diffs < thr)) for thr in LDDT_THRESHOLDS)

            if p_pts_swap is not None and p_valid_swap is not None:
                d_pred_sw = np.linalg.norm(p_pts_swap[:, None, :] - mapped[None, :, :], axis=2)
                if not bool(np.all(p_valid_swap)):
                    d_pred_sw = np.where(p_valid_swap[:, None], d_pred_sw, np.inf)
                diffs_sw = np.abs(d_pred_sw[mask_res] - d_ref_res[mask_res])
                sw_hits = sum(float(np.sum(diffs_sw < thr)) for thr in LDDT_THRESHOLDS)
                if sw_hits > best_res_hits:
                    best_res_hits = sw_hits

            total_preserved_sum += best_res_hits

        if total_pairs > 0:
            score = total_preserved_sum / (n_thr * float(total_pairs))
            if score > best_lddt:
                best_lddt = score

    if round_digits is None:
        return best_rmsd, best_lddt
    return round(best_rmsd, round_digits), round(best_lddt, round_digits)


def _ensure_structure(st_or_path: gemmi.Structure | Path | str) -> gemmi.Structure:
    """Return a gemmi.Structure from either an in-memory structure or a PDB/mmCIF path."""
    if isinstance(st_or_path, gemmi.Structure):
        return st_or_path
    return _load_structure(Path(st_or_path))


def _extract_protein_heavy_atoms(
    st: gemmi.Structure,
) -> dict[tuple[str, int, str], tuple[tuple[str, int, str], np.ndarray]]:
    """Extract protein heavy atoms keyed by ``(chain, resseq, atom_name)`` from model 0."""
    atoms: dict[tuple[str, int, str], tuple[tuple[str, int, str], np.ndarray]] = {}
    if len(st) == 0:
        return atoms
    for ch in st[0]:
        for res in ch:
            if not _is_aa(res) or res.seqid.num is None:
                continue
            resseq = int(res.seqid.num)
            res_key = (ch.name, resseq, str(res.seqid.icode))
            for a in res.first_conformer():
                if a.is_hydrogen():
                    continue
                key = (ch.name, resseq, a.name)
                if key not in atoms:
                    atoms[key] = (
                        res_key,
                        np.array([a.pos.x, a.pos.y, a.pos.z], dtype=np.float64),
                    )
    return atoms


def _pairwise_distances(pts: np.ndarray) -> np.ndarray:
    """Fast pure-NumPy Euclidean pairwise distance matrix for an ``(N, 3)`` array."""
    centered = pts - np.mean(pts, axis=0, keepdims=True)
    sq = np.sum(centered * centered, axis=1, keepdims=True)
    d2 = sq + sq.T - 2.0 * (centered @ centered.T)
    np.maximum(d2, 0.0, out=d2)
    return np.asarray(np.sqrt(d2), dtype=np.float64)


def compute_lddt_lp(
    ref_st: gemmi.Structure | Path | str,
    pred_st: gemmi.Structure | Path | str,
    *,
    ref_mol: Chem.Mol | None = None,
    pred_mol: Chem.Mol | None = None,
    bs_radius: float = 4.0,
    inclusion_radius: float = LDDT_LP_INCLUSION_RADIUS,
    thresholds: tuple[float, ...] = LDDT_THRESHOLDS,
    symmetric_swaps: bool = True,
    penalize_missing: bool = True,
    pocket_mode: str = "p2p",
) -> float:
    """Compute OpenStructure 2.12.0-aligned protein-only all-heavy-atom lDDT (LDDT-LP).

    Uses sequence-aligned active 1:1 heterodimer mapping (handling multi-dimer P43212 ASUs,
    multi-char chain IDs like AAA/BBB, and point-mutant constructs like C143S/R107K), evaluates
    inter-residue distance preservation within ``inclusion_radius`` (default ``15.0 A``) across
    ``thresholds`` (default ``(0.5, 1.0, 2.0, 4.0) A``), resolves chemically equivalent 7-AA
    symmetric sidechain swaps (TYR, PHE, ASP, GLU, ARG, VAL, LEU; excluding ASN and GLN), and
    penalizes missing predicted heavy atoms in the reference denominator.

    When ``ref_mol`` is provided, defaults to ``pocket_mode="p2p"`` (Pocket-to-Pocket, matching
    OpenStructure 2.12.0 ``SCRMSDScorer`` exactly): evaluates unique inter-residue heavy-atom pairs
    where both atoms belong to binding-site residues having at least one heavy atom within
    ``bs_radius`` (default ``4.0 A``) of ``ref_mol``. Pass ``pocket_mode="p2a"`` for legacy
    Pocket-to-All evaluation (source atom in binding site, target atom anywhere within
    ``inclusion_radius``).
    """
    ref = _ensure_structure(ref_st)
    pred = _ensure_structure(pred_st)
    if len(ref) == 0 or len(pred) == 0:
        return 0.0

    ref_lig: np.ndarray | None = None
    if ref_mol is not None:
        ref_h = Chem.RemoveAllHs(Chem.Mol(ref_mol))
        if ref_h.GetNumConformers() == 0 or ref_h.GetNumAtoms() == 0:
            return 0.0
        conf = ref_h.GetConformer()
        ref_lig = np.array(
            [
                [
                    conf.GetAtomPosition(i).x,
                    conf.GetAtomPosition(i).y,
                    conf.GetAtomPosition(i).z,
                ]
                for i in range(ref_h.GetNumAtoms())
            ],
            dtype=np.float64,
        )

    pred_lig: np.ndarray | None = None
    if pred_mol is not None:
        pred_h_lp = Chem.RemoveAllHs(Chem.Mol(pred_mol))
        if pred_h_lp.GetNumConformers() > 0 and pred_h_lp.GetNumAtoms() > 0:
            pconf = pred_h_lp.GetConformer()
            pred_lig = np.array(
                [
                    [
                        pconf.GetAtomPosition(i).x,
                        pconf.GetAtomPosition(i).y,
                        pconf.GetAtomPosition(i).z,
                    ]
                    for i in range(pred_h_lp.GetNumAtoms())
                ],
                dtype=np.float64,
            )
    elif ref_lig is not None:
        # Check if pred has multiple NS3-sized chains (multi-dimer ASU) when pred_mol is None.
        # Evaluate each candidate NS3 dimer in pred's OWN coordinate frame (SE(3)-invariant!)
        # rather than applying ref_lig across frames (RC-O19 fix).
        ns3_cands = [ch for ch in pred[0] if sum(1 for r in ch if _is_aa(r)) >= 100]
        if len(ns3_cands) >= 2:
            best_score = 0.0
            for ch in ns3_cands:
                ca_pts = [
                    [a.pos.x, a.pos.y, a.pos.z]
                    for r in ch
                    if _is_aa(r)
                    for a in r
                    if a.name.strip() == "CA"
                ]
                if not ca_pts:
                    continue
                centroid = np.mean(np.asarray(ca_pts, dtype=np.float64), axis=0, keepdims=True)
                rw_c = Chem.RWMol()
                rw_c.AddAtom(Chem.Atom(6))
                m_c = rw_c.GetMol()
                cf_c = Chem.Conformer(1)
                cf_c.SetAtomPosition(
                    0, (float(centroid[0, 0]), float(centroid[0, 1]), float(centroid[0, 2]))
                )
                m_c.AddConformer(cf_c, assignId=True)
                sc = compute_lddt_lp(
                    ref,
                    pred,
                    ref_mol=ref_mol,
                    pred_mol=m_c,
                    bs_radius=bs_radius,
                    inclusion_radius=inclusion_radius,
                    thresholds=thresholds,
                    symmetric_swaps=symmetric_swaps,
                    penalize_missing=penalize_missing,
                    pocket_mode=pocket_mode,
                )
                if sc > best_score:
                    best_score = sc
            return best_score
        pred_lig = ref_lig

    ref_ns2b, ref_ns3 = _get_polymer_residue_lists(ref[0], ref_lig_coords=ref_lig)
    all_ref_res = ref_ns2b + ref_ns3
    if not all_ref_res:
        return 0.0

    aligned_pairs = _align_residue_pairs(
        ref, pred, ref_lig_coords=ref_lig, pred_lig_coords=pred_lig, allow_mutations=True
    )
    aligned_map: dict[int, gemmi.Residue] = {id(rr): pr for rr, pr in aligned_pairs}

    ref_pts_list: list[list[float]] = []
    pred_pts_list: list[list[float]] = []
    pred_valid_list: list[bool] = []
    res_idx_list: list[int] = []
    atom_names_list: list[str] = []
    res_std_names: list[str] = []

    for r_i, rr in enumerate(all_ref_res):
        std_rname = _std_aa_name(rr.name)
        res_std_names.append(std_rname)
        pr = aligned_map.get(id(rr))
        pr_atoms: dict[str, gemmi.Position] = {}
        if pr is not None:
            for pa in pr.first_conformer():
                if (
                    not pa.is_hydrogen()
                    and pa.element.name not in ("H", "D")
                    and pa.name not in pr_atoms
                ):
                    pr_atoms[pa.name] = pa.pos
        seen_names: set[str] = set()
        for ra in rr.first_conformer():
            if ra.is_hydrogen() or ra.element.name in ("H", "D"):
                continue
            if ra.name in seen_names:
                continue
            seen_names.add(ra.name)
            has_pred = ra.name in pr_atoms
            if not penalize_missing and not has_pred:
                continue
            ref_pts_list.append([ra.pos.x, ra.pos.y, ra.pos.z])
            if has_pred:
                pp = pr_atoms[ra.name]
                pred_pts_list.append([pp.x, pp.y, pp.z])
                pred_valid_list.append(True)
            else:
                pred_pts_list.append([0.0, 0.0, 0.0])
                pred_valid_list.append(False)
            res_idx_list.append(r_i)
            atom_names_list.append(ra.name)

    n_atoms = len(ref_pts_list)
    if n_atoms < 2:
        return 0.0

    ref_pts = np.asarray(ref_pts_list, dtype=np.float64)
    pred_pts = np.asarray(pred_pts_list, dtype=np.float64)
    pred_valid = np.asarray(pred_valid_list, dtype=bool)
    res_idx = np.asarray(res_idx_list, dtype=np.int64)

    d_ref = _pairwise_distances(ref_pts)
    diff_res = res_idx[:, None] != res_idx[None, :]
    incl = diff_res & (d_ref <= float(inclusion_radius)) & (d_ref > 0.0)

    if ref_lig is not None:
        d_lig = np.linalg.norm(ref_pts[:, None, :] - ref_lig[None, :, :], axis=2)
        min_d_atom = np.min(d_lig, axis=1)
        bs_res_ids = set(res_idx[min_d_atom <= float(bs_radius)].tolist())
        if not bs_res_ids:
            return 0.0
        in_bs = np.isin(res_idx, list(bs_res_ids))
        mode = pocket_mode.lower()
        if mode == "p2p":
            mask = np.triu(incl & in_bs[:, None] & in_bs[None, :], k=1)
        elif mode == "p2a":
            mask = incl & in_bs[:, None]
        else:
            msg = f"Invalid pocket_mode={pocket_mode!r}; expected 'p2p' or 'p2a'"
            raise ValueError(msg)
    else:
        mask = np.triu(incl, k=1)

    if not bool(np.any(mask)):
        return 0.0

    # Resolve chemically equivalent 7-AA sidechain atom swaps (TYR, PHE, ASP, GLU, ARG, VAL, LEU)
    # via 2-pass per-residue coordinate ascent maximizing preserved distance pairs in `mask`.
    if symmetric_swaps:
        # Collect atoms participating in `mask` (as either source row or target column)
        active_atoms = np.any(mask, axis=1) | np.any(mask, axis=0)
        res_to_atom_indices: dict[int, dict[str, int]] = {}
        for idx in range(n_atoms):
            if active_atoms[idx]:
                r_i = int(res_idx[idx])
                res_to_atom_indices.setdefault(r_i, {})[atom_names_list[idx]] = idx

        swappable_res: list[list[tuple[int, int]]] = []
        for r_i, name_map in res_to_atom_indices.items():
            std_name = res_std_names[r_i]
            swap_pairs = _SYMMETRIC_SIDECHAIN_SWAPS.get(std_name)
            if not swap_pairs:
                continue
            idx_pairs: list[tuple[int, int]] = []
            for a1, a2 in swap_pairs:
                i1 = name_map.get(a1)
                i2 = name_map.get(a2)
                if i1 is not None and i2 is not None and (pred_valid[i1] or pred_valid[i2]):
                    idx_pairs.append((i1, i2))
            if idx_pairs:
                swappable_res.append(idx_pairs)

        if swappable_res:
            pred_pts = pred_pts.copy()
            pred_valid = pred_valid.copy()
            thr_arr = np.asarray(thresholds, dtype=np.float64)
            for _pass in range(2):
                changed = False
                for idx_pairs in swappable_res:
                    involved = [i for pair in idx_pairs for i in pair]
                    # Compute current hits for all masked pairs touching any atom in `involved`
                    cur_hits = 0
                    alt_hits = 0
                    # Build swapped coordinates for involved atoms
                    swap_map: dict[int, int] = {}
                    for i1, i2 in idx_pairs:
                        swap_map[i1] = i2
                        swap_map[i2] = i1
                    for i in involved:
                        # Row contacts (i -> j) and col contacts (j -> i)
                        row_j = np.flatnonzero(mask[i])
                        col_j = np.flatnonzero(mask[:, i])
                        j_swap = swap_map[i]
                        for js, is_row in ((row_j, True), (col_j, False)):
                            if len(js) == 0:
                                continue
                            ref_d = d_ref[i, js] if is_row else d_ref[js, i]
                            # Unswapped
                            if pred_valid[i]:
                                d_cur = np.linalg.norm(pred_pts[js] - pred_pts[i], axis=1)
                                d_cur = np.where(pred_valid[js], d_cur, np.inf)
                            else:
                                d_cur = np.full(len(js), np.inf)
                            diff_cur = np.abs(d_cur - ref_d)
                            cur_hits += int(np.sum(diff_cur[:, None] < thr_arr[None, :]))
                            # Swapped
                            if pred_valid[j_swap]:
                                d_alt = np.linalg.norm(pred_pts[js] - pred_pts[j_swap], axis=1)
                                d_alt = np.where(pred_valid[js], d_alt, np.inf)
                            else:
                                d_alt = np.full(len(js), np.inf)
                            diff_alt = np.abs(d_alt - ref_d)
                            alt_hits += int(np.sum(diff_alt[:, None] < thr_arr[None, :]))
                    if alt_hits > cur_hits:
                        for i1, i2 in idx_pairs:
                            pred_pts[[i1, i2]] = pred_pts[[i2, i1]]
                            pred_valid[[i1, i2]] = pred_valid[[i2, i1]]
                        changed = True
                if not changed:
                    break

    d_pred = _pairwise_distances(pred_pts)
    if not bool(np.all(pred_valid)):
        pair_valid = pred_valid[:, None] & pred_valid[None, :]
        d_pred = np.where(pair_valid, d_pred, np.inf)

    diffs = np.abs(d_pred[mask] - d_ref[mask])
    score = float(np.mean([float(np.mean(diffs < thr)) for thr in thresholds]))
    return round(score, 6)


def paired_bootstrap_test(
    base_hits: np.ndarray,
    cand_hits: np.ndarray,
    base_rmsd: np.ndarray,
    cand_rmsd: np.ndarray,
    *,
    n_resamples: int = 10_000,
    rmsd_clip: float = 5.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Run deterministic 10,000-resample paired bootstrap on composite hit rate and clipped RMSD."""
    bh = np.asarray(base_hits, dtype=np.float64)
    ch = np.asarray(cand_hits, dtype=np.float64)
    br_raw = np.asarray(base_rmsd, dtype=np.float64)
    cr_raw = np.asarray(cand_rmsd, dtype=np.float64)
    n = len(bh)
    if n == 0 or len(ch) != n or len(br_raw) != n or len(cr_raw) != n:
        msg = "Paired bootstrap arrays must be non-empty and equal length"
        raise ValueError(msg)
    if not (
        np.all(np.isfinite(bh))
        and np.all(np.isfinite(ch))
        and np.all(np.isfinite(br_raw))
        and np.all(np.isfinite(cr_raw))
    ):
        msg = "Paired bootstrap arrays must contain only finite values (no NaN/inf)"
        raise ValueError(msg)
    br = np.clip(br_raw, 0.0, rmsd_clip)
    cr = np.clip(cr_raw, 0.0, rmsd_clip)

    dh = ch - bh
    dr = cr - br
    n10 = int(np.sum((ch > 0.5) & (bh <= 0.5)))
    n01 = int(np.sum((bh > 0.5) & (ch <= 0.5)))

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_dh = np.mean(dh[idx], axis=1)
    boot_dr = np.mean(dr[idx], axis=1)

    # One-sided paired bootstrap p-values: H1: cand_hit > base_hit, cand_rmsd < base_rmsd
    p_hit_one_sided = float(np.mean(boot_dh <= 0.0))
    p_rmsd_one_sided = float(np.mean(boot_dr >= 0.0))
    return {
        "n": n,
        "n_resamples": n_resamples,
        "seed": seed,
        "base_hit_rate": float(np.mean(bh)),
        "cand_hit_rate": float(np.mean(ch)),
        "delta_hit_rate": float(np.mean(dh)),
        "n10": n10,
        "n01": n01,
        "net_hits": n10 - n01,
        "ci95_delta_hit": [
            float(np.percentile(boot_dh, 2.5)),
            float(np.percentile(boot_dh, 97.5)),
        ],
        "p_hit_one_sided": p_hit_one_sided,
        "base_mean_clipped_rmsd": float(np.mean(br)),
        "cand_mean_clipped_rmsd": float(np.mean(cr)),
        "delta_clipped_rmsd": float(np.mean(dr)),
        "ci95_delta_clipped_rmsd": [
            float(np.percentile(boot_dr, 2.5)),
            float(np.percentile(boot_dr, 97.5)),
        ],
        "p_rmsd_one_sided": p_rmsd_one_sided,
    }


def evaluate_promotion_gates_v2(
    base_rows: list[dict[str, Any]],
    cand_rows: list[dict[str, Any]],
    *,
    n_resamples: int = 10_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate all 5 calibrated RQ-8 Stage-2/3 promotion gates on paired per-target rows."""
    base_by_id = {str(r["target_id"]): r for r in base_rows}
    cand_by_id = {str(r["target_id"]): r for r in cand_rows}
    if set(base_by_id) != set(cand_by_id):
        missing = sorted(set(base_by_id) - set(cand_by_id))
        extra = sorted(set(cand_by_id) - set(base_by_id))
        msg = (
            f"Target ID mismatch between baseline ({len(base_by_id)}) and candidate "
            f"({len(cand_by_id)}): missing={missing[:5]}, extra={extra[:5]}"
        )
        raise ValueError(msg)
    common_ids = sorted(base_by_id)
    bh = np.array([1.0 if base_by_id[k]["success"] else 0.0 for k in common_ids])
    ch = np.array([1.0 if cand_by_id[k]["success"] else 0.0 for k in common_ids])
    br = np.array([float(base_by_id[k]["bisy_rmsd"]) for k in common_ids])
    cr = np.array([float(cand_by_id[k]["bisy_rmsd"]) for k in common_ids])
    blp = np.array([float(base_by_id[k]["lddt_lp"]) for k in common_ids])
    clp = np.array([float(cand_by_id[k]["lddt_lp"]) for k in common_ids])
    cpb = np.array([bool(cand_by_id[k]["pb_all_pass"]) for k in common_ids])

    boot = paired_bootstrap_test(bh, ch, br, cr, n_resamples=n_resamples, seed=seed)
    delta_mean_rmsd = float(np.mean(cr) - np.mean(br))
    delta_mean_lddt_lp = float(np.mean(clp) - np.mean(blp))
    pb_rate = float(np.mean(cpb))

    # Gate 5: 0 non-jitter (|BiSyRMSD - 1.50| > 0.15 A) stratum regressions > 1
    stratum_non_jitter_n01: dict[str, int] = {}
    for k in common_ids:
        b, c = base_by_id[k], cand_by_id[k]
        if (
            b["success"]
            and not c["success"]
            and (
                abs(float(b["bisy_rmsd"]) - 1.50) > 0.15 or abs(float(c["bisy_rmsd"]) - 1.50) > 0.15
            )
        ):
            st_key = str(b.get("stratum", b.get("tier_v2", "all")))
            stratum_non_jitter_n01[st_key] = stratum_non_jitter_n01.get(st_key, 0) + 1

    max_stratum_reg = max(stratum_non_jitter_n01.values(), default=0)
    gate1 = (
        (boot["p_hit_one_sided"] < 0.05 or boot["p_rmsd_one_sided"] < 0.05)
        and (boot["net_hits"] >= 4)
        and (boot["n01"] <= max(2, int(0.20 * boot["n10"])))
    )
    gate2 = delta_mean_rmsd <= -0.02
    gate3 = pb_rate == 1.0
    gate4 = delta_mean_lddt_lp >= -0.0005
    gate5 = max_stratum_reg <= 1

    return {
        "n_targets": len(common_ids),
        "bootstrap": boot,
        "delta_mean_bisy_rmsd": delta_mean_rmsd,
        "delta_mean_lddt_lp": delta_mean_lddt_lp,
        "pb27_pass_rate": pb_rate,
        "stratum_non_jitter_n01": stratum_non_jitter_n01,
        "gates": {
            "G1_bootstrap_and_net_hits": gate1,
            "G2_delta_mean_rmsd_le_neg002": gate2,
            "G3_pb27_100pct": gate3,
            "G4_delta_lddt_lp_ge_neg00005": gate4,
            "G5_zero_stratum_non_jitter_reg_gt_1": gate5,
        },
        "all_gates_pass": bool(gate1 and gate2 and gate3 and gate4 and gate5),
    }


def run_posebusters_22(
    pred_mol: Chem.Mol,
    ref_mol: Chem.Mol,
    prot_pdb_path: Path,
) -> tuple[bool, int, str]:
    """Run PoseBusters v0.6.5 ``redock`` (28 columns total; 27 non-RMSD validity checks).

    Retains the historical function name ``run_posebusters_22`` for backward compatibility
    with existing callers while checking all 27 non-RMSD columns returned by PoseBusters v0.6.5.
    """
    from posebusters import PoseBusters

    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        pred_sdf = tmp_p / "pred.sdf"
        ref_sdf = tmp_p / "ref.sdf"
        w1 = Chem.SDWriter(str(pred_sdf))
        w1.write(pred_mol)
        w1.close()
        w2 = Chem.SDWriter(str(ref_sdf))
        w2.write(ref_mol)
        w2.close()

        import pandas as pd

        pb = PoseBusters(config="redock")
        df = pb.bust([pred_sdf], ref_sdf, prot_pdb_path)
        row = df.iloc[0]
        failed = [
            str(col)
            for col in df.columns
            if "rmsd" not in str(col).lower() and (bool(pd.isna(row[col])) or not bool(row[col]))
        ]
        return (len(failed) == 0), len(failed), ";".join(failed)


def score_complex(
    ref_cif: Path,
    comp_id: str,
    smiles: str,
    pred_st: gemmi.Structure,
    pred_mol: Chem.Mol,
    prot_pdb_for_pb: Path,
    auth_seq_id: str | None = None,
    *,
    bs_radius: float = 4.0,
) -> PoseScore:
    """Evaluate a predicted complex on all three OpenBind Challenge 1 criteria."""
    ref_st = _load_structure(ref_cif)
    ref_st.remove_alternative_conformations()
    pred_clean = pred_st.clone()
    pred_clean.remove_alternative_conformations()
    ref_mol, _ = extract_ligand_mol_from_structure(ref_st, comp_id, smiles, auth_seq_id=auth_seq_id)
    pred_no_h = Chem.RemoveAllHs(pred_mol)
    raw_bisy, raw_lddt_pli = compute_bisy_rmsd_and_lddt_pli(
        ref_st, ref_mol, pred_clean, pred_no_h, bs_radius=bs_radius, round_digits=None
    )
    lddt_lp = compute_lddt_lp(ref_st, pred_clean, ref_mol=ref_mol, bs_radius=bs_radius)
    pb_pass, pb_n_fail, pb_fails = run_posebusters_22(pred_mol, ref_mol, prot_pdb_for_pb)
    success = (raw_bisy < 1.50) and (raw_lddt_pli > 0.80) and pb_pass
    return PoseScore(
        bisy_rmsd=round(raw_bisy, 6),
        lddt_pli=round(raw_lddt_pli, 6),
        pb_all_pass=pb_pass,
        pb_n_failed=pb_n_fail,
        pb_failed_checks=pb_fails,
        success=success,
        lddt_lp=lddt_lp,
    )
