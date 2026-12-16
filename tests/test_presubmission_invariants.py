# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Regression & hard release-gate tests from the pre-submission adversarial review.

Covers all S0/S1 defects caught before building the final submission archive:
  - PR1-01: _protonate_lig_in_place_ph48 atom-order preservation & zero formal-charge leak
            (fixing 42 leaked N1+/N2+ PDBs and blind_challenge_112 CIP R->S flip)
  - PR1-03: _predict_cofold_quadrant 50/50 tie-breaking via winning candidate's Tyr161 state
  - PR1-04 / PR2-01: MIN_SYMWALL_CLEARANCE_A == 2.35 harmonization & MAX_UNRELIEVED_STRAIN_KCAL cap
  - PR2-02: borderline_t1_only compound unlock_reasons token parsing
  - PR2-03 / PR1-07: gates.check_protein_bond_integrity inter-residue C(i)-N(i+1) peptide bonds
                     + L-amino acid CA chirality + non-blank element + ligand charge check
"""

from __future__ import annotations

import sys
from pathlib import Path

import gemmi
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import select_and_assemble as s3  # noqa: E402
from scienting.openbind1.validation.gates import (  # noqa: E402
    check_heavy_atom_3d_chirality,
    check_protein_bond_integrity,
    run_post_serialization_gate,
)

REC_7H1T = REPO_ROOT / "data/holo_library/receptors_154/7H1T.pdb"
REC_7I9N = REPO_ROOT / "data/holo_library/receptors_154/7I9N.pdb"
SOAK_7H1T = REPO_ROOT / "data/holo_library/receptors_soak_ph48/7H1T.pdb"


def _embed_3d_heavy(smiles: str, seed: int = 42) -> Chem.Mol:
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None
    mol_h = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    params.numThreads = 1
    assert AllChem.EmbedMolecule(mol_h, params) >= 0
    return Chem.RemoveAllHs(mol_h)


def test_protonate_lig_in_place_preserves_atom_order_and_zero_motion_rmsd() -> None:
    """PR1-01: _protonate_lig_in_place_ph48 must preserve exact mol_noh atom order (0.0 A RMSD)."""
    test_smiles = [
        "NC(=N)c1ccc(CC(=O)Nc2ccccc2)cc1",  # benzamidine (+1)
        "c1ccccc1C(=O)Nc2ccc(F)cc2",  # non-canonical neutral amide
        "c1ccncc1C(=O)NCCc1ccccc1",  # pyridine (+1)
        "Cc1cc(C=O)c(O)c(C(=O)N2CC[C@H](CN(C)C)C2)c1",  # blind_challenge_112 (+1, chiral)
    ]
    for smi in test_smiles:
        mr = _embed_3d_heavy(smi)
        mp = s3._protonate_lig_in_place_ph48(mr)
        assert mp.GetNumAtoms() == mr.GetNumAtoms()
        xr = s3.get_heavy_coords(mr)
        xp = s3.get_heavy_coords(mp)
        rmsd = float(np.sqrt(np.mean(np.sum((xp - xr) ** 2, axis=1))))
        assert rmsd == 0.0, f"Atom-order scrambling detected for {smi}: 0-motion RMSD={rmsd}"
        assert np.array_equal(s3.get_heavy_rvdw(mr), s3.get_heavy_rvdw(mp))
        assert s3.compute_max_bond_stretch(mr, mp) == 0.0


def test_relax_ligand_soak_preserves_official_formal_charge_and_cip(tmp_path: Path) -> None:
    """PR1-01: Soak relief on blind_challenge_112 must NOT leak N1+ or flip IUPAC-2013 CIP R->S."""
    smi = "Cc1cc(C=O)c(O)c(C(=O)N2CC[C@H](CN(C)C)C2)c1"
    # Place ligand near S1 pocket center of 7H1T so soak shell includes pocket residues
    st_rec = gemmi.read_structure(str(REC_7H1T))
    st_soak = gemmi.read_structure(str(SOAK_7H1T))
    rec_lines, n_h = s3.clean_receptor_pdb_lines_1476(st_rec)
    assert n_h == 1476

    asp129_cg = next(
        a.pos for r in st_rec[0]["B"] if r.seqid.num == 129 for a in r if a.name == "CG"
    )
    mol_raw = _embed_3d_heavy(smi)
    conf = mol_raw.GetConformer()
    cen = s3.get_heavy_coords(mol_raw).mean(axis=0)
    shift = np.array([asp129_cg.x, asp129_cg.y, asp129_cg.z]) + np.array([0.0, 0.0, 4.0]) - cen
    for i in range(mol_raw.GetNumAtoms()):
        p = conf.GetAtomPosition(i)
        conf.SetAtomPosition(
            i, (float(p.x + shift[0]), float(p.y + shift[1]), float(p.z + shift[2]))
        )

    mol_rel, _, _, _ = s3.relax_ligand_in_soak_structure_mmff94s(
        mol_raw, st_soak, shell_radius_a=6.0, tether_wall_a=0.20, tether_k_kcal=80.0, max_its=50
    )
    assert Chem.GetFormalCharge(mol_rel) == 0, "Leaked pH 4.8 formal charge onto mol_rel!"
    pdb_txt = s3.serialize_canonical_flavor4_pdb(rec_lines, mol_rel)
    lig_lines = [ln for ln in pdb_txt.splitlines() if ln.startswith(("HETATM", "CONECT"))]
    mol_reloaded = Chem.MolFromPDBBlock(
        "\n".join([*lig_lines, "END"]) + "\n", sanitize=True, removeHs=True, proximityBonding=False
    )
    assert mol_reloaded is not None
    assert Chem.GetFormalCharge(mol_reloaded) == 0
    ok_ch, msg_ch = check_heavy_atom_3d_chirality(mol_reloaded, smi)
    assert ok_ch, f"CIP mismatch after soak serialization: {msg_ch}"

    # Verify gates.run_post_serialization_gate rejects injected N1+ and blank element columns
    p_clean = tmp_path / "clean.pdb"
    p_clean.write_text(pdb_txt)
    gres_clean = run_post_serialization_gate(p_clean, expected_smiles=smi, run_posebusters=False)
    assert not any("ligand_formal_charge_mismatch" in e for e in gres_clean.errors)
    assert not any("missing_lig_element" in e for e in gres_clean.errors)

    # Inject leaked N1+ on the first LIG N atom (exact blind_challenge_112 bug)
    leaked_lines = []
    injected = False
    for ln in pdb_txt.splitlines():
        if not injected and ln.startswith("HETATM") and ln[76:78].strip() == "N":
            ln = ln[:78].ljust(78) + "1+"
            injected = True
        leaked_lines.append(ln)
    assert injected
    p_leaked = tmp_path / "leaked_charge.pdb"
    p_leaked.write_text("\n".join(leaked_lines) + "\n")
    gres_leaked = run_post_serialization_gate(p_leaked, expected_smiles=smi, run_posebusters=False)
    assert not gres_leaked.passed
    assert any("ligand_formal_charge_mismatch" in e for e in gres_leaked.errors)
    # Also verify stage3 reload_and_verify_pdb_text rejects leaked charge pre-AssignBondOrders
    ref_3d = s3.make_ref_3d_mol(smi)
    ver_leaked = s3.reload_and_verify_pdb_text("\n".join(leaked_lines) + "\n", smi, ref_3d)
    assert not ver_leaked["ok"]
    assert "ligand_formal_charge_mismatch" in ver_leaked["pb_fails"]

    # Inject canceling +1/-1 zwitterion leak (net charge 0 == 0, OR5-02 / OR6-02)
    zwit_lines = []
    inj_n, inj_o = False, False
    for ln in pdb_txt.splitlines():
        if not inj_n and ln.startswith("HETATM") and ln[76:78].strip() == "N":
            ln = ln[:78].ljust(78) + "1+"
            inj_n = True
        elif not inj_o and ln.startswith("HETATM") and ln[76:78].strip() == "O":
            ln = ln[:78].ljust(78) + "1-"
            inj_o = True
        zwit_lines.append(ln)
    assert inj_n and inj_o
    p_zwit = tmp_path / "zwit_leak.pdb"
    p_zwit.write_text("\n".join(zwit_lines) + "\n")
    gres_zwit = run_post_serialization_gate(p_zwit, expected_smiles=smi, run_posebusters=False)
    assert not gres_zwit.passed
    assert any("ligand_formal_charge_mismatch" in e for e in gres_zwit.errors)
    ver_zwit = s3.reload_and_verify_pdb_text("\n".join(zwit_lines) + "\n", smi, ref_3d)
    assert not ver_zwit["ok"]
    assert "ligand_formal_charge_mismatch" in ver_zwit["pb_fails"]

    # Inject valence-breaking 2+ on C (causes sanitize=True -> None; must fail closed!)
    val_lines = []
    inj_c = False
    for ln in pdb_txt.splitlines():
        if not inj_c and ln.startswith("HETATM") and ln[76:78].strip() == "C":
            ln = ln[:78].ljust(78) + "2+"
            inj_c = True
        val_lines.append(ln)
    assert inj_c
    p_val = tmp_path / "valence_leak.pdb"
    p_val.write_text("\n".join(val_lines) + "\n")
    gres_val = run_post_serialization_gate(p_val, expected_smiles=smi, run_posebusters=False)
    assert not gres_val.passed
    assert any("ligand_formal_charge_mismatch" in e for e in gres_val.errors)

    # Blank out element column (cols 77-78) on first LIG atom
    blank_el_lines = []
    blanked = False
    for ln in pdb_txt.splitlines():
        if not blanked and ln.startswith("HETATM"):
            ln = ln[:76] + "  " + ln[78:]
            blanked = True
        blank_el_lines.append(ln)
    p_blank = tmp_path / "blank_el.pdb"
    p_blank.write_text("\n".join(blank_el_lines) + "\n")
    gres_blank = run_post_serialization_gate(p_blank, expected_smiles=smi, run_posebusters=False)
    assert not gres_blank.passed
    assert any("missing_lig_element" in e for e in gres_blank.errors)


def test_gates_catches_inter_residue_peptide_bonds_and_d_amino_acid() -> None:
    """PR2-03 / PR1-07: check_protein_bond_integrity catches peptide breaks & D-AA inversions."""
    for p in (REC_7H1T, REC_7I9N):
        st = gemmi.read_structure(str(p))
        ok, viols = check_protein_bond_integrity(st)
        assert ok, f"Clean crystal {p.name} falsely flagged: {viols[:3]}"

    # 1. Compressed peptide overlap (blind_challenge_064: B:LEU76-VAL77 = 0.979 A)
    st_ov = gemmi.read_structure(str(REC_7H1T))
    r76 = next(r for r in st_ov[0]["B"] if r.seqid.num == 76)
    r77 = next(r for r in st_ov[0]["B"] if r.seqid.num == 77)
    c76 = r76["C"][0].pos
    n77 = r77["N"][0].pos
    vec = np.array([n77.x - c76.x, n77.y - c76.y, n77.z - c76.z])
    vec = vec / np.linalg.norm(vec) * 0.98
    r77["N"][0].pos = gemmi.Position(c76.x + vec[0], c76.y + vec[1], c76.z + vec[2])
    ok_ov, viols_ov = check_protein_bond_integrity(st_ov)
    assert not ok_ov and any("peptide" in v for v in viols_ov)

    # 2. Stretched peptide bond (blind_challenge_019: B:ALA132-GLY133 = 1.703 A)
    st_str = gemmi.read_structure(str(REC_7H1T))
    r132 = next(r for r in st_str[0]["B"] if r.seqid.num == 132)
    r133 = next(r for r in st_str[0]["B"] if r.seqid.num == 133)
    c132 = r132["C"][0].pos
    n133 = r133["N"][0].pos
    vec2 = np.array([n133.x - c132.x, n133.y - c132.y, n133.z - c132.z])
    vec2 = vec2 / np.linalg.norm(vec2) * 1.75
    r133["N"][0].pos = gemmi.Position(c132.x + vec2[0], c132.y + vec2[1], c132.z + vec2[2])
    ok_str, viols_str = check_protein_bond_integrity(st_str)
    assert not ok_str and any("peptide" in v for v in viols_str)

    # 3. D-amino acid CA inversion
    st_daa = gemmi.read_structure(str(REC_7H1T))
    r51 = next(r for r in st_daa[0]["B"] if r.seqid.num == 51)  # HIS
    p_n = np.array([r51["N"][0].pos.x, r51["N"][0].pos.y, r51["N"][0].pos.z])
    p_ca = np.array([r51["CA"][0].pos.x, r51["CA"][0].pos.y, r51["CA"][0].pos.z])
    p_c = np.array([r51["C"][0].pos.x, r51["C"][0].pos.y, r51["C"][0].pos.z])
    p_cb = np.array([r51["CB"][0].pos.x, r51["CB"][0].pos.y, r51["CB"][0].pos.z])
    normal = np.cross(p_n - p_ca, p_c - p_ca)
    normal /= np.linalg.norm(normal)
    cb_reflected = p_cb - 2.0 * np.dot(p_cb - p_ca, normal) * normal
    r51["CB"][0].pos = gemmi.Position(*cb_reflected.tolist())
    ok_daa, viols_daa = check_protein_bond_integrity(st_daa)
    assert not ok_daa and any("D_amino_acid_CA_inversion" in v for v in viols_daa)

    # 4. Exact planar CA (det == 0.0, OR5-06)
    st_pl = gemmi.read_structure(str(REC_7H1T))
    r51p = next(r for r in st_pl[0]["B"] if r.seqid.num == 51)
    p_n2 = np.array([r51p["N"][0].pos.x, r51p["N"][0].pos.y, r51p["N"][0].pos.z])
    p_ca2 = np.array([r51p["CA"][0].pos.x, r51p["CA"][0].pos.y, r51p["CA"][0].pos.z])
    p_c2 = np.array([r51p["C"][0].pos.x, r51p["C"][0].pos.y, r51p["C"][0].pos.z])
    p_cb2 = np.array([r51p["CB"][0].pos.x, r51p["CB"][0].pos.y, r51p["CB"][0].pos.z])
    nrm = np.cross(p_n2 - p_ca2, p_c2 - p_ca2)
    nrm /= np.linalg.norm(nrm)
    cb_planar = p_cb2 - np.dot(p_cb2 - p_ca2, nrm) * nrm
    r51p["CB"][0].pos = gemmi.Position(*cb_planar.tolist())
    ok_pl, viols_pl = check_protein_bond_integrity(st_pl)
    assert not ok_pl and any("D_amino_acid_CA_inversion" in v for v in viols_pl)


def test_predict_cofold_quadrant_breaks_50_50_tie_using_winner_state() -> None:
    """PR1-03: On 50/50 Tyr161 split, use winning candidate's e5['tyr161_state']."""
    diag_tie = {"cofold_tyr161_expanded_frac": 0.50, "cofold_asp129_gminus_frac": 0.20}
    assert s3._predict_cofold_quadrant(diag_tie, {"e5": {"tyr161_state": "compact"}}) == "compact_t"
    assert (
        s3._predict_cofold_quadrant(diag_tie, {"e5": {"tyr161_state": "expanded"}}) == "expanded_t"
    )
    # Non-tie cases still follow global consensus
    diag_exp = {"cofold_tyr161_expanded_frac": 0.80, "cofold_asp129_gminus_frac": 0.80}
    assert (
        s3._predict_cofold_quadrant(diag_exp, {"e5": {"tyr161_state": "compact"}}) == "expanded_g-"
    )


def test_symwall_threshold_harmonized_and_strain_cap_set() -> None:
    """PR1-04 / PR2-01: Strict pool symwall matches release gate & strain cap is bounded."""
    assert s3.MIN_SYMWALL_CLEARANCE_A == s3.P4322_GATE_MIN_CLEARANCE_A == 2.35
    assert s3.MAX_COFOLD_RAW_STRAIN_KCAL == 25.0
    assert s3.MAX_UNRELIEVED_STRAIN_KCAL == 50.0


def test_uppercase_halogen_pdb_atom_names() -> None:
    """OR6-06: Halogens serialize with uppercase PDB v3.3 atom names (CL1/BR1)."""
    st_rec = gemmi.read_structure(str(REC_7H1T))
    rec_lines, _ = s3.clean_receptor_pdb_lines_1476(st_rec)
    mol = _embed_3d_heavy("Clc1ccc(Br)cc1")
    pdb_txt = s3.serialize_canonical_flavor4_pdb(rec_lines, mol)
    lig_names = [ln[12:16].strip() for ln in pdb_txt.splitlines() if ln.startswith("HETATM")]
    assert "CL1" in lig_names and "BR1" in lig_names
    assert "Cl1" not in lig_names and "Br1" not in lig_names


def test_serialized_pdb_rounding_peptide_bond_gate() -> None:
    """Stage-4 regression: float64 <= 1.650 A peptide bond rounding > 1.650 A must be caught."""
    st = gemmi.read_structure(str(REC_7H1T))
    r60 = next(r for r in st[0]["A"] if r.seqid.num == 60)
    r61 = next(r for r in st[0]["A"] if r.seqid.num == 61)
    # Construct C-N with float64 dist <= 1.650 A whose %8.3f PDB-rounded coordinates
    # cross > 1.650 A (exact blind_challenge_328 bug).
    c_pos = r60["C"][0].pos
    cy, cz = round(c_pos.y, 3), round(c_pos.z, 3)
    cx = round(c_pos.x, 3) - 0.0006  # rounds to round(c_pos.x, 3) - 0.001
    nx = round(c_pos.x, 3) + 1.6493  # rounds to round(c_pos.x, 3) + 1.649 -> dx_pdb = 1.6500
    ny = cy + 0.0156  # rounds to cy + 0.016 -> dist_pdb = 1.650078
    r60["C"][0].pos = gemmi.Position(cx, cy, cz)
    r61["N"][0].pos = gemmi.Position(nx, ny, cz)
    d_f64 = r60["C"][0].pos.dist(r61["N"][0].pos)
    assert d_f64 <= 1.650, f"Expected float64 dist <= 1.650, got {d_f64}"
    _, viols_f64 = check_protein_bond_integrity(st)
    assert not any("A:THR60-TRP61" in v and "peptide" in v for v in viols_f64)
    rec_lines, _ = s3.clean_receptor_pdb_lines_1476(st)
    st_pdb = gemmi.read_pdb_string("\n".join(rec_lines) + "\nEND\n")
    ok_pdb, viols_pdb = check_protein_bond_integrity(st_pdb)
    assert not ok_pdb and any("A:THR60-TRP61" in v and "peptide" in v for v in viols_pdb)
