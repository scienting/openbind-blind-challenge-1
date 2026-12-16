# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Native-frame protein-ligand interaction, buried SASA, and physicochemical descriptor audits."""

from __future__ import annotations

from typing import Any

import gemmi
import numpy as np
from rdkit import Chem
from rdkit.Chem import QED, Descriptors, GraphDescriptors, Lipinski, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

from scienting.openbind1.prep import protonate_ligand_ph48
from scienting.openbind1.structure_analysis.alignment import (
    ReferenceFrame7H2O,
    select_best_altloc_heavy_atoms,
)
from scienting.openbind1.structure_analysis.geometry import (
    FloatArray,
    compute_shrake_rupley_sasa,
    vdw_radius_for_element,
)
from scienting.openbind1.structure_analysis.interaction_geometry import (
    detect_planar_aromatic_rings,
    extract_protein_aromatic_rings,
    is_auffinger_halogen_bond,
    is_plip_pi_stack,
    ring_centroid_and_normal,
)
from scienting.openbind1.structure_analysis.types import (
    ACIDIC_RESIDUES,
    ACIDIC_SIDECHAIN_O_ATOMS,
    BASIC_RESIDUES,
    BASIC_SIDECHAIN_N_ATOMS,
    BONDI_VDW_RADII_A,
    CANONICAL_NS2B_RANGE,
    CANONICAL_NS3_RANGE,
    CATALYTIC_TRIAD_RESIDUES,
    HALOGEN_ACCEPTOR_ELEMENTS,
    HALOGEN_DONOR_ELEMENTS,
    HALOGEN_MAX_COVALENT_BOND_A,
    HALOGEN_MIN_COVALENT_BOND_A,
    HALOGEN_NON_ACCEPTOR_PROTEIN_ATOMS,
    HBOND_MAX_DIST_A,
    HYDROPHOBIC_MAX_DIST_A,
    MAX_LIGAND_PROTEIN_CONTACT_DIST_A,
    NS2B_COFACTOR_POCKET_RESIDUES,
    OXYANION_HOLE_RESIDUES,
    S1_POCKET_RESIDUES,
    S2_POCKET_RESIDUES,
    SALT_BRIDGE_MAX_DIST_A,
    StructureAnalysisError,
)
from scienting.openbind1.triage import EXCLUDE_SOLVENTS_IONS


def compute_ligand_rdkit_descriptors(smiles: str) -> dict[str, Any]:
    """Compute comprehensive 2D RDKit physicochemical and pH-4.8 protonation descriptors.

    Args:
        smiles: Input ligand SMILES string.

    Returns:
        Dictionary of molecular weight, LogP, TPSA, HBD/HBA, rotatable bonds, Fsp3,
        QED, Bertz complexity, ring counts, stereo counts, Lipinski/Ro3 flags, and
        pH 7.4 vs. pH 4.8 formal charges.

    Raises:
        StructureAnalysisError: If ``smiles`` cannot be parsed by RDKit.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        msg = f"Invalid SMILES passed to compute_ligand_rdkit_descriptors: {smiles!r}"
        raise StructureAnalysisError(msg)

    desc_mod: Any = Descriptors
    lip_mod: Any = Lipinski
    qed_fn: Any = QED.qed
    bertz_fn: Any = GraphDescriptors.BertzCT

    mw = float(desc_mod.MolWt(mol))
    clogp = float(desc_mod.MolLogP(mol))
    tpsa = float(rdMolDescriptors.CalcTPSA(mol))
    hbd = int(lip_mod.NumHDonors(mol))
    hba = int(lip_mod.NumHAcceptors(mol))
    rot = int(lip_mod.NumRotatableBonds(mol))
    fsp3 = float(rdMolDescriptors.CalcFractionCSP3(mol))
    qed_val = float(qed_fn(mol))
    bertz = float(bertz_fn(mol))
    n_rings = int(rdMolDescriptors.CalcNumRings(mol))
    n_arom_rings = int(rdMolDescriptors.CalcNumAromaticRings(mol))
    n_ha = int(mol.GetNumHeavyAtoms())
    q_input = int(Chem.GetFormalCharge(mol))

    _, q_ph48, prot_smi = protonate_ligand_ph48(smiles)
    chiral_fn: Any = Chem.FindMolChiralCenters
    all_chiral = chiral_fn(mol, includeUnassigned=True)
    n_defined_stereo = sum(1 for _, code in all_chiral if code in ("R", "S"))
    n_undef_stereo = sum(1 for _, code in all_chiral if code == "?")
    scaf_fn: Any = MurckoScaffold.MurckoScaffoldSmiles
    scaf = str(scaf_fn(mol=mol))

    lipinski_violations = int(mw > 500.0) + int(clogp > 5.0) + int(hbd > 5) + int(hba > 10)
    ro3_pass = bool(mw <= 300.0 and clogp <= 3.0 and hbd <= 3 and hba <= 3 and rot <= 3)

    return {
        "heavy_atoms": n_ha,
        "molecular_weight_da": round(mw, 2),
        "clogp": round(clogp, 3),
        "tpsa_a2": round(tpsa, 2),
        "hbd": hbd,
        "hba": hba,
        "rotatable_bonds": rot,
        "fsp3": round(fsp3, 4),
        "qed": round(qed_val, 4),
        "bertz_ct": round(bertz, 2),
        "ring_count": n_rings,
        "aromatic_ring_count": n_arom_rings,
        "formal_charge_input": q_input,
        "formal_charge_ph48": int(q_ph48),
        "smiles_ph48": prot_smi,
        "charge_changed_at_ph48": int(q_ph48) != q_input,
        "defined_stereo_centers": n_defined_stereo,
        "undefined_stereo_centers": n_undef_stereo,
        "lipinski_violations": lipinski_violations,
        "ro3_fragment_pass": ro3_pass,
        "murcko_scaffold": scaf,
    }


_PROTEIN_RING_SPECS: dict[str, tuple[tuple[str, ...], ...]] = {
    "PHE": (("CG", "CD1", "CD2", "CE1", "CE2", "CZ"),),
    "TYR": (("CG", "CD1", "CD2", "CE1", "CE2", "CZ"),),
    "HIS": (("CG", "ND1", "CD2", "CE1", "NE2"),),
    "TRP": (
        ("CG", "CD1", "NE1", "CE2", "CD2"),
        ("CD2", "CE2", "CE3", "CZ2", "CZ3", "CH2"),
    ),
}

_ProteinFrame = tuple[
    FloatArray,
    FloatArray,
    list[tuple[str, int, str, str, str]],
    list[tuple[FloatArray, FloatArray]],
]


def _dominant_ligand_altloc(residue: gemmi.Residue) -> str | None:
    """Return the highest-occupancy non-empty altloc on a ligand residue, or ``None``."""
    alt_occs: dict[str, list[float]] = {}
    for atom in residue:
        if atom.element.name == "H":
            continue
        alt = "" if atom.altloc == "\x00" else atom.altloc.strip().upper()
        if alt:
            alt_occs.setdefault(alt, []).append(float(atom.occ))
    if not alt_occs:
        return None
    return max(alt_occs, key=lambda a: (float(np.mean(alt_occs[a])), a == "A"))


def _build_protein_interaction_frame(
    unit: dict[str, Any],
    *,
    preferred_altloc: str | None,
) -> _ProteinFrame | None:
    """Build native-frame protein coordinates, vdW radii, metadata, and aromatic rings."""
    a_start, _ = CANONICAL_NS2B_RANGE
    b_start, _ = CANONICAL_NS3_RANGE
    prot_coords: list[FloatArray] = []
    prot_radii: list[float] = []
    prot_meta: list[tuple[str, int, str, str, str]] = []
    prot_rings: list[tuple[FloatArray, FloatArray]] = []

    for chain_label, offset, umap in (("A", a_start, unit["m_a"]), ("B", b_start, unit["m_b"])):
        for idx, res in umap.items():
            rnum = idx + offset
            rname = res.name.upper()
            amap = select_best_altloc_heavy_atoms(res, preferred_altloc=preferred_altloc)
            for aname, (xyz, elem, _, _) in amap.items():
                prot_coords.append(xyz)
                prot_radii.append(vdw_radius_for_element(elem))
                prot_meta.append((chain_label, rnum, rname, aname, elem))
            if preferred_altloc is not None:
                ring_specs = _PROTEIN_RING_SPECS.get(rname)
                if ring_specs is not None:
                    for atom_names in ring_specs:
                        if all(an in amap for an in atom_names):
                            pts = np.array([amap[an][0] for an in atom_names], dtype=np.float64)
                            fitted = ring_centroid_and_normal(pts)
                            if fitted is not None:
                                prot_rings.append((fitted[0], fitted[1]))

    if not prot_coords:
        return None
    if preferred_altloc is None:
        prot_rings = extract_protein_aromatic_rings(unit)
    return (
        np.array(prot_coords, dtype=np.float64),
        np.array(prot_radii, dtype=np.float64),
        prot_meta,
        prot_rings,
    )


def extract_ligand_interactions(
    *,
    pdb_id: str,
    source_dataset: str,
    st: gemmi.Structure,
    unit: dict[str, Any],
    rot: FloatArray,
    trans: FloatArray,
    ref: ReferenceFrame7H2O,
) -> list[dict[str, Any]]:
    """Compute native-frame protein-ligand contacts, buried SASA, and subpocket engagement."""
    base_frame = _build_protein_interaction_frame(unit, preferred_altloc=None)
    if base_frame is None:
        return []
    prot_frames: dict[str | None, _ProteinFrame] = {None: base_frame}
    max_xb_dist = max(BONDI_VDW_RADII_A[x] for x in HALOGEN_DONOR_ELEMENTS) + max(
        BONDI_VDW_RADII_A[y] for y in HALOGEN_ACCEPTOR_ELEMENTS
    )
    pair_cutoff_a = max(
        HBOND_MAX_DIST_A, HYDROPHOBIC_MAX_DIST_A, SALT_BRIDGE_MAX_DIST_A, max_xb_dist
    )

    rows: list[dict[str, Any]] = []
    for ch in st[0]:
        for res in ch:
            rname = res.name.upper()
            if (
                gemmi.find_tabulated_residue(rname).is_amino_acid()
                or rname in EXCLUDE_SOLVENTS_IONS
            ):
                continue
            lig_alt = _dominant_ligand_altloc(res)
            amap = select_best_altloc_heavy_atoms(res, preferred_altloc=lig_alt)
            if len(amap) < 6:
                continue
            if lig_alt not in prot_frames:
                matched_frame = _build_protein_interaction_frame(unit, preferred_altloc=lig_alt)
                prot_frames[lig_alt] = matched_frame if matched_frame is not None else base_frame
            p_xyz, p_rad, prot_meta, prot_rings = prot_frames[lig_alt]
            l_names = list(amap.keys())
            l_xyz = np.array([amap[n][0] for n in l_names], dtype=np.float64)
            l_elems = [amap[n][1] for n in l_names]
            l_rad = np.array([vdw_radius_for_element(e) for e in l_elems], dtype=np.float64)

            dmat = np.linalg.norm(l_xyz[:, None, :] - p_xyz[None, :, :], axis=2)
            min_prot_dist = float(np.min(dmat))
            if min_prot_dist > MAX_LIGAND_PROTEIN_CONTACT_DIST_A:
                continue

            sasa_free = float(np.sum(compute_shrake_rupley_sasa(l_xyz, l_rad)))
            comb_xyz = np.vstack([l_xyz, p_xyz])
            comb_rad = np.concatenate([l_rad, p_rad])
            lig_idx = np.arange(l_xyz.shape[0], dtype=np.intp)
            sasa_bound = float(
                np.sum(compute_shrake_rupley_sasa(comb_xyz, comb_rad, subset_indices=lig_idx))
            )
            delta_sasa = max(0.0, sasa_free - sasa_bound)
            buried_frac = delta_sasa / sasa_free if sasa_free > 0.0 else 0.0

            n_hbonds = 0
            n_hydrophobic = 0
            n_salt_bridges = 0
            n_halogen_bonds = 0
            contact_res_4a: set[tuple[str, int]] = set()
            lig_dmat = np.linalg.norm(l_xyz[:, None, :] - l_xyz[None, :, :], axis=2)
            for li, lelem in enumerate(l_elems):
                c_nbr_xyz: FloatArray | None = None
                if lelem in HALOGEN_DONOR_ELEMENTS and l_xyz.shape[0] > 1:
                    row_d = lig_dmat[li].copy()
                    row_d[li] = float("inf")
                    nbr_i = int(np.argmin(row_d))
                    d_nbr = float(row_d[nbr_i])
                    if (
                        l_elems[nbr_i] == "C"
                        and HALOGEN_MIN_COVALENT_BOND_A <= d_nbr <= HALOGEN_MAX_COVALENT_BOND_A
                    ):
                        c_nbr_xyz = l_xyz[nbr_i]
                for pi in np.flatnonzero(dmat[li] <= pair_cutoff_a):
                    dist = float(dmat[li, pi])
                    pch, prnum, prname, paname, pelem = prot_meta[int(pi)]
                    if dist <= HYDROPHOBIC_MAX_DIST_A:
                        contact_res_4a.add((pch, prnum))
                    if dist <= HBOND_MAX_DIST_A and lelem in ("N", "O") and pelem in ("N", "O"):
                        n_hbonds += 1
                    if dist <= HYDROPHOBIC_MAX_DIST_A and lelem == "C" and pelem == "C":
                        n_hydrophobic += 1
                    if dist <= SALT_BRIDGE_MAX_DIST_A and (
                        (
                            lelem == "N"
                            and prname in ACIDIC_RESIDUES
                            and paname in ACIDIC_SIDECHAIN_O_ATOMS
                        )
                        or (
                            lelem == "O"
                            and prname in BASIC_RESIDUES
                            and paname in BASIC_SIDECHAIN_N_ATOMS
                        )
                    ):
                        n_salt_bridges += 1
                    is_lewis_acceptor = (
                        pelem in HALOGEN_ACCEPTOR_ELEMENTS
                        and paname != "N"
                        and (prname, paname) not in HALOGEN_NON_ACCEPTOR_PROTEIN_ATOMS
                    )
                    if is_lewis_acceptor and is_auffinger_halogen_bond(
                        c_nbr_xyz, l_xyz[li], lelem, p_xyz[int(pi)], pelem
                    ):
                        n_halogen_bonds += 1

            lig_rings = detect_planar_aromatic_rings(amap)
            n_pi_stacks = sum(
                1
                for lc, ln in lig_rings
                for pc, pn in prot_rings
                if is_plip_pi_stack(lc, ln, pc, pn)
            )

            centroid_7h2o = np.mean(l_xyz, axis=0) @ rot.T + trans
            rows.append(
                {
                    "pdb_id": pdb_id,
                    "source_dataset": source_dataset,
                    "comp_id": rname,
                    "auth_asym_id": ch.name,
                    "auth_seq_id": str(res.seqid.num) if res.seqid.num is not None else "",
                    "heavy_atoms": len(amap),
                    "min_protein_dist_a": round(min_prot_dist, 4),
                    "dist_to_7h2o_ortho_centroid_a": round(
                        float(np.linalg.norm(centroid_7h2o - ref.orthosteric_centroid)), 3
                    ),
                    "ligand_sasa_free_a2": round(sasa_free, 2),
                    "ligand_sasa_bound_a2": round(sasa_bound, 2),
                    "ligand_buried_sasa_a2": round(delta_sasa, 2),
                    "ligand_buried_frac": round(buried_frac, 4),
                    "n_contact_residues_4a": len(contact_res_4a),
                    "n_hbond_atom_pairs": n_hbonds,
                    "n_hydrophobic_atom_pairs": n_hydrophobic,
                    "n_salt_bridge_atom_pairs": n_salt_bridges,
                    "n_halogen_bonds": n_halogen_bonds,
                    "n_pi_stack_interactions": n_pi_stacks,
                    "contacts_catalytic_triad": bool(contact_res_4a & CATALYTIC_TRIAD_RESIDUES),
                    "contacts_oxyanion_hole": bool(contact_res_4a & OXYANION_HOLE_RESIDUES),
                    "contacts_s1_pocket": bool(contact_res_4a & S1_POCKET_RESIDUES),
                    "contacts_s2_pocket": bool(contact_res_4a & S2_POCKET_RESIDUES),
                    "contacts_ns2b_cofactor": bool(contact_res_4a & NS2B_COFACTOR_POCKET_RESIDUES),
                    "contacts_tyr161": ("B", 161) in contact_res_4a,
                    "contacts_asp129": ("B", 129) in contact_res_4a,
                }
            )
    return rows
