# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Comprehensive unit & integration tests for scoring, experimental curation, prep, and gates."""

from __future__ import annotations

import json
import subprocess
import zipfile
from pathlib import Path

import gemmi
import numpy as np
import polars as pl
import pytest
from rdkit import Chem

from scienting.openbind1.experimental_benchmark import (
    _parse_mmcif_experimental_meta,
    assign_benchmark_tier,
)
from scienting.openbind1.prep import (
    flag_special_chemotypes,
    protonate_ligand_ph48,
    write_clean_pdbqt_from_amber,
)
from scienting.openbind1.scoring import (
    _align_residue_pairs,
    compute_bisy_rmsd_and_lddt_pli,
    extract_ligand_mol_from_structure,
    run_posebusters_22,
    score_complex,
)
from scienting.openbind1.triage import _load_structure
from scienting.openbind1.validation import (
    check_heavy_atom_3d_chirality,
    check_protein_bond_integrity,
    run_post_serialization_gate,
    validate_submission_zip,
)


def _locate_data_root() -> Path | None:
    candidates: list[Path] = [Path("data")]
    try:
        common = subprocess.check_output(
            ["git", "rev-parse", "--git-common-dir"], text=True, stderr=subprocess.DEVNULL
        ).strip()
        if common:
            candidates.append(Path(common).resolve().parent / "data")
    except Exception:
        pass
    for cand in candidates:
        if (cand / "raw" / "openbind1_inputs" / "files" / "pdb_000029hn.cif.gz").exists():
            return cand
    return None


REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = _locate_data_root()
HAS_DATA = DATA_ROOT is not None


def _write_canonical_3chain_pdb(
    rec_st: gemmi.Structure,
    lig_mol: Chem.Mol,
    out_pdb: Path,
    *,
    include_conect: bool = True,
    duplicate_atom_name: bool = False,
) -> None:
    st = rec_st.clone()
    st.remove_hydrogens()
    for ch in list(st[0]):
        if ch.name not in ("A", "B"):
            st[0].remove_chain(ch.name)
        else:
            for i in range(len(ch) - 1, -1, -1):
                if not gemmi.find_tabulated_residue(ch[i].name).is_amino_acid():
                    del ch[i]
    rec_lines = [ln for ln in st.make_pdb_string().splitlines() if ln.startswith(("ATOM  ", "TER"))]
    m_noh = Chem.RemoveHs(Chem.Mol(lig_mol))
    counts: dict[str, int] = {}
    for atom in m_noh.GetAtoms():
        sym = atom.GetSymbol()
        counts[sym] = counts.get(sym, 0) + 1
        raw = (
            f"{sym}1"
            if (duplicate_atom_name and sym == "C" and counts[sym] <= 2)
            else f"{sym}{counts[sym]}"
        )
        pname = f" {raw:<3s}" if (len(sym) == 1 and len(raw) <= 3) else f"{raw:<4s}"[:4]
        info = Chem.AtomPDBResidueInfo()
        info.SetResidueName("LIG")
        info.SetChainId("C")
        info.SetResidueNumber(1)
        info.SetIsHeteroAtom(True)
        info.SetName(pname)
        atom.SetMonomerInfo(info)

    max_ser = max(
        int(ln[6:11])
        for ln in rec_lines
        if ln.startswith(("ATOM  ", "TER")) and len(ln) >= 11 and ln[6:11].strip().isdigit()
    )
    lig_lines = Chem.MolToPDBBlock(m_noh, flavor=0).splitlines()
    out_lines = list(rec_lines)
    for ln in lig_lines:
        if ln.startswith(("HETATM", "ATOM  ")):
            ser = int(ln[6:11]) + max_ser
            out_lines.append(f"{ln[:6]}{ser:5d}{ln[11:]}")
        elif ln.startswith("CONECT") and include_conect:
            toks = [
                int(ln[i : i + 5]) + max_ser
                for i in range(6, len(ln), 5)
                if ln[i : i + 5].strip().isdigit()
            ]
            out_lines.append("CONECT" + "".join(f"{t:5d}" for t in toks))
    out_lines.append("END")
    out_pdb.write_text("\n".join(out_lines) + "\n")


# ---------------------------------------------------------------------------
# 1. scoring.py tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_DATA, reason="Requires local OpenBind raw mmCIF dataset")
@pytest.mark.parametrize(
    ("pdb_id", "comp_id", "auth_seq_id", "smiles", "expected_heavy"),
    [
        ("7IB7", "A1CDN", "201", "COc1cccc2c1CNC2", 11),
        ("9QS2", "A1I9X", "201", "Cn1cc(cn1)C(=O)NCc2ccccn2", 16),
        (
            "9RM4",
            "A1JHM",
            "201",
            "CC(C)(CO)NC(=O)c1cc(cc(c1)Cl)NC(=O)c2ccc([nH]2)CN(C)C",
            27,
        ),
        (
            "9RM6",
            "A1JHN",
            "301",
            "c1cc2c(cc1NC(=O)c3cc(cc4c3cn[nH]4)Cl)CNC2",
            22,
        ),
        (
            "9RM7",
            "A1JHL",
            "202",
            "Cc1cc(cc(c1)C(F)(F)F)[C@@H](C(=O)NCC(F)F)Nc2ccc3c(c2)CNC3",
            29,
        ),
    ],
)
def test_scoring_explicit_h_structures_load_and_self_score(
    pdb_id: str,
    comp_id: str,
    auth_seq_id: str,
    smiles: str,
    expected_heavy: int,
) -> None:
    """Explicit-H mmCIF ligands (7IB7, 9QS2, 9RM4, 9RM6, 9RM7) extract cleanly & self-score 0/1."""
    assert DATA_ROOT is not None
    cif = DATA_ROOT / "raw" / "openbind1_inputs" / "files" / f"pdb_0000{pdb_id.lower()}.cif.gz"
    st = _load_structure(cif)
    mol, coords = extract_ligand_mol_from_structure(st, comp_id, smiles, auth_seq_id=auth_seq_id)
    assert mol.GetNumAtoms() == expected_heavy
    assert coords.shape == (expected_heavy, 3)
    assert all(a.GetAtomicNum() > 1 for a in mol.GetAtoms())

    rmsd, lddt = compute_bisy_rmsd_and_lddt_pli(st, mol, st, mol)
    assert rmsd == 0.0
    assert lddt == 1.0


@pytest.mark.skipif(not HAS_DATA, reason="Requires local OpenBind raw mmCIF dataset")
def test_scoring_raw_mmcif_with_altlocs_self_scores_exact_lddt_1() -> None:
    """Raw gemmi.read_structure (with altlocs intact, e.g. 7IB7) self-scores lDDT-PLI == 1.0."""
    assert DATA_ROOT is not None
    cif = DATA_ROOT / "raw" / "openbind1_inputs" / "files" / "pdb_00007ib7.cif.gz"
    raw_st = gemmi.read_structure(str(cif))
    mol, _ = extract_ligand_mol_from_structure(
        raw_st, "A1CDN", "COc1cccc2c1CNC2", auth_seq_id="201"
    )
    rmsd, lddt = compute_bisy_rmsd_and_lddt_pli(raw_st, mol, raw_st, mol)
    assert rmsd == 0.0
    assert lddt == 1.0


@pytest.mark.skipif(not HAS_DATA, reason="Requires local OpenBind raw mmCIF dataset")
def test_scoring_full_score_complex_and_posebusters_27_checks(tmp_path: Path) -> None:
    """score_complex passes on 7IB7 and PoseBusters docstring cites 28 cols / 27 non-RMSD checks."""
    assert DATA_ROOT is not None
    assert "28 columns" in (run_posebusters_22.__doc__ or "")
    assert "27 non-RMSD" in (run_posebusters_22.__doc__ or "")

    cif = DATA_ROOT / "raw" / "openbind1_inputs" / "files" / "pdb_00007ib7.cif.gz"
    st = _load_structure(cif)
    smi = "COc1cccc2c1CNC2"
    mol, _ = extract_ligand_mol_from_structure(st, "A1CDN", smi, auth_seq_id="201")
    prot = st.clone()
    prot.remove_hydrogens()
    for ch in prot[0]:
        for i in range(len(ch) - 1, -1, -1):
            if not gemmi.find_tabulated_residue(ch[i].name).is_amino_acid():
                del ch[i]
    prot_pdb = tmp_path / "7ib7_prot.pdb"
    prot.write_pdb(str(prot_pdb))

    res = score_complex(cif, "A1CDN", smi, st, mol, prot_pdb, auth_seq_id="201")
    assert res.bisy_rmsd == 0.0
    assert res.lddt_pli == 1.0
    assert res.pb_all_pass is True
    assert res.pb_n_failed == 0
    assert res.success is True


@pytest.mark.skipif(not HAS_DATA, reason="Requires local OpenBind raw mmCIF dataset")
def test_scoring_per_chain_alignment_prevents_cross_chain_matching() -> None:
    """_align_residue_pairs aligns Chain A to Chain A and Chain B to Chain B separately."""
    assert DATA_ROOT is not None
    st_ref = _load_structure(
        DATA_ROOT / "raw" / "openbind1_inputs" / "files" / "pdb_000029hn.cif.gz"
    )
    st_pred = st_ref.clone()
    # Truncate the last 6 residues of Chain A: they must NEVER match onto Chain B!
    ch_a = st_pred[0]["A"]
    del ch_a[-6:]

    pairs = _align_residue_pairs(st_ref, st_pred)
    ref_a_ids = {id(r) for r in st_ref[0]["A"]}
    ref_b_ids = {id(r) for r in st_ref[0]["B"]}
    pred_a_ids = {id(r) for r in st_pred[0]["A"]}
    pred_b_ids = {id(r) for r in st_pred[0]["B"]}

    assert len(pairs) > 150
    for rr, pr in pairs:
        if id(rr) in ref_a_ids:
            assert id(pr) in pred_a_ids, "Chain A residue cross-matched onto Chain B!"
        if id(rr) in ref_b_ids:
            assert id(pr) in pred_b_ids, "Chain B residue cross-matched onto Chain A!"


@pytest.mark.skipif(not HAS_DATA, reason="Requires local OpenBind raw mmCIF dataset")
def test_scoring_chirality_and_protonation_symmetry_matching() -> None:
    """Chiral inversion gives (20.0, 0.0) with no identity fallback; +1 pH 4.8 protomer matches."""
    assert DATA_ROOT is not None
    cif = DATA_ROOT / "raw" / "openbind1_inputs" / "files" / "pdb_00009rm7.cif.gz"
    smi = "Cc1cc(cc(c1)C(F)(F)F)[C@@H](C(=O)NCC(F)F)Nc2ccc3c(c2)CNC3"
    st = _load_structure(cif)
    ref_mol, _ = extract_ligand_mol_from_structure(st, "A1JHL", smi, auth_seq_id="202")

    # 1. Mirror z -> -z inverts the [C@@H] stereocenter -> must be rejected (20.0, 0.0)
    mol_inv = Chem.Mol(ref_mol)
    conf = mol_inv.GetConformer()
    for i in range(mol_inv.GetNumAtoms()):
        pt = conf.GetAtomPosition(i)
        conf.SetAtomPosition(i, (pt.x, pt.y, -pt.z))
    rmsd_inv, lddt_inv = compute_bisy_rmsd_and_lddt_pli(st, ref_mol, st, mol_inv)
    assert rmsd_inv == 20.0
    assert lddt_inv == 0.0

    # 2. Protonated pH 4.8 (+1 isoindoline) with same 3D coordinates matches cleanly -> 0.0 / 1.0
    mol_prot = Chem.RWMol(ref_mol)
    # Protonate the isoindoline secondary amine nitrogen
    for atom in mol_prot.GetAtoms():
        if atom.GetAtomicNum() == 7 and atom.GetDegree() == 2 and not atom.GetIsAromatic():
            nbrs_sp3 = all(not nb.GetIsAromatic() for nb in atom.GetNeighbors())
            has_carbonyl = any(
                any(b.GetAtomicNum() == 8 for b in nb.GetNeighbors()) for nb in atom.GetNeighbors()
            )
            if nbrs_sp3 and not has_carbonyl:
                atom.SetFormalCharge(1)
    pred_prot = mol_prot.GetMol()
    Chem.SanitizeMol(pred_prot)
    assert Chem.GetFormalCharge(pred_prot) == 1
    rmsd_p, lddt_p = compute_bisy_rmsd_and_lddt_pli(st, ref_mol, st, pred_prot)
    assert rmsd_p == 0.0
    assert lddt_p == 1.0


@pytest.mark.skipif(not HAS_DATA, reason="Requires local OpenBind raw mmCIF dataset")
def test_scoring_lddt_pli_penalizes_missing_atoms_and_handles_symmetric_sidechain_swaps() -> None:
    """Missing contact atoms reduce lDDT-PLI; symmetric sidechain swaps preserve lDDT-PLI=1.0."""
    assert DATA_ROOT is not None
    cif = DATA_ROOT / "raw" / "openbind1_inputs" / "files" / "pdb_00007ib7.cif.gz"
    smi = "COc1cccc2c1CNC2"
    st = _load_structure(cif)
    mol, _ = extract_ligand_mol_from_structure(st, "A1CDN", smi, auth_seq_id="201")

    # 1. Swap ALL symmetric sidechain atoms (TYR/PHE/ASP/GLU/ARG/VAL/LEU)
    st_sw = st.clone()
    swaps = {
        "TYR": (("CD1", "CD2"), ("CE1", "CE2")),
        "PHE": (("CD1", "CD2"), ("CE1", "CE2")),
        "ASP": (("OD1", "OD2"),),
        "GLU": (("OE1", "OE2"),),
        "ARG": (("NH1", "NH2"),),
        "VAL": (("CG1", "CG2"),),
        "LEU": (("CD1", "CD2"),),
    }
    for ch in st_sw[0]:
        for res in ch:
            for a1, a2 in swaps.get(res.name, ()):
                if a1 in res and a2 in res:
                    p1 = gemmi.Position(res[a1][0].pos)
                    p2 = gemmi.Position(res[a2][0].pos)
                    res[a1][0].pos = p2
                    res[a2][0].pos = p1
    rmsd_sw, lddt_sw = compute_bisy_rmsd_and_lddt_pli(st, mol, st_sw, mol)
    assert rmsd_sw == 0.0
    assert lddt_sw == 1.0

    # 2. Delete pocket contact sidechain atoms (e.g. Tyr161 sidechain & Asp83) -> lDDT-PLI < 1.0
    st_missing = st.clone()
    for ch in st_missing[0]:
        if ch.name == "A":
            for i in range(len(ch) - 1, -1, -1):
                if ch[i].seqid.num is not None and ch[i].seqid.num >= 80:
                    del ch[i]
    rmsd_m, lddt_m = compute_bisy_rmsd_and_lddt_pli(st, mol, st_missing, mol)
    assert rmsd_m == 0.0
    assert lddt_m < 0.85


# ---------------------------------------------------------------------------
# 2. experimental_benchmark.py tests
# ---------------------------------------------------------------------------


def test_experimental_benchmark_gold_filter_fails_closed_on_missing_density() -> None:
    """Missing rscc or ediam must NEVER pass into Gold_P4322_Benchmark."""
    base_kwargs = {
        "is_p4322": True,
        "conf_state": "closed_p4322",
        "is_covalent": False,
        "site": "Box 1: Orthosteric (S1-S2)",
        "min_sym_dist": 5.0,
        "resolution": 1.7,
        "mean_occ": 1.0,
    }
    assert assign_benchmark_tier(rscc=0.92, ediam=0.75, **base_kwargs) == "Gold_P4322_Benchmark"
    assert assign_benchmark_tier(rscc=None, ediam=0.75, **base_kwargs) == "Silver_PanDDA_PartialOcc"
    assert assign_benchmark_tier(rscc=0.92, ediam=None, **base_kwargs) == "Silver_PanDDA_PartialOcc"
    assert assign_benchmark_tier(rscc=None, ediam=None, **base_kwargs) == "Silver_PanDDA_PartialOcc"
    assert assign_benchmark_tier(rscc=0.55, ediam=0.75, **base_kwargs) == "Excluded_LowDensity"


@pytest.mark.skipif(not HAS_DATA, reason="Requires local OpenBind raw mmCIF dataset")
def test_experimental_benchmark_honest_dmso_soak_vs_drop_parsing() -> None:
    """Distinguishes crystallization-drop DMSO text from modeled soak-buffer DMS molecules."""
    assert DATA_ROOT is not None
    files_dir = DATA_ROOT / "raw" / "openbind1_inputs" / "files"

    # 7H1H has modeled soak-buffer DMS in the structure, not in _exptl_crystal_grow.pdbx_details
    meta_dms = _parse_mmcif_experimental_meta(files_dir / "pdb_00007h1h.cif.gz")
    assert meta_dms["has_dmso_in_crystallization_drop"] is False
    assert meta_dms["has_modeled_dmso"] is True
    assert meta_dms["dmso_source"] == "modeled_soak_buffer"
    assert meta_dms["has_dmso"] is True

    # 29HN apo crystal has neither drop text mention nor modeled DMS
    meta_29hn = _parse_mmcif_experimental_meta(files_dir / "pdb_000029hn.cif.gz")
    assert meta_29hn["has_dmso_in_crystallization_drop"] is False
    assert meta_29hn["has_modeled_dmso"] is False
    assert meta_29hn["dmso_source"] == "none_recorded"
    assert meta_29hn["has_dmso"] is False


# ---------------------------------------------------------------------------
# 3. prep/protonation.py tests
# ---------------------------------------------------------------------------


def test_protonate_ligand_ph48_chemical_rules() -> None:
    """Verify deterministic pH 4.8 / 20% DMSO protonation rules across key chemotypes."""
    # Isoindoline -> +1
    m_iso, q_iso, smi_iso = protonate_ligand_ph48("COc1cccc2c1CNC2")
    assert q_iso == 1
    assert "[NH2+]" in smi_iso
    assert m_iso.GetNumAtoms() == 11

    # Carboxylic acid & deprotonated carboxylate -> neutral COOH at pH 4.8 / 20% DMSO
    _, q_acid, smi_acid = protonate_ligand_ph48("CC(=O)O")
    assert q_acid == 0
    _, q_deprot, smi_deprot = protonate_ligand_ph48("CC(=O)[O-]")
    assert q_deprot == 0
    assert smi_acid == smi_deprot

    # Piperidine & benzylamine -> +1; piperazine monoprotonated -> +1 (pKa2 suppression)
    _, q_pip, _ = protonate_ligand_ph48("C1CCNCC1")
    assert q_pip == 1
    _, q_bzn, _ = protonate_ligand_ph48("NCc1ccccc1")
    assert q_bzn == 1
    _, q_ppz, _ = protonate_ligand_ph48("C1CNCCN1")
    assert q_ppz == 1

    # Amidine & guanidine -> +1
    _, q_amid, _ = protonate_ligand_ph48("NC(=N)c1ccccc1")
    assert q_amid == 1
    _, q_guan, _ = protonate_ligand_ph48("NC(=N)NC")
    assert q_guan == 1

    # Imidazole & benzimidazole -> +1
    _, q_imid, _ = protonate_ligand_ph48("c1c[nH]cn1")
    assert q_imid == 1
    _, q_benz, _ = protonate_ligand_ph48("c1ccc2[nH]cnc2c1")
    assert q_benz == 1

    # Amide, aniline, indoline, nitro preserved as neutral (0 net formal charge, nitro intact)
    _, q_amide, _ = protonate_ligand_ph48("CC(=O)Nc1ccccc1")
    assert q_amide == 0
    _, q_indoline, _ = protonate_ligand_ph48("O=C(Nc1ccc2c(c1)NCC2)c1cccc2cc[nH]c12")
    assert q_indoline == 0
    m_nitro, q_nitro, smi_nitro = protonate_ligand_ph48("O=[N+]([O-])c1ccc(CN)cc1")
    assert q_nitro == 1
    assert "[N+](=O)[O-]" in smi_nitro or "[O-][N+](=O)" in smi_nitro
    assert any(a.GetFormalCharge() == -1 for a in m_nitro.GetAtoms())

    # Chirality strictly preserved on chiral isoindoline (9RM7)
    smi_9rm7 = "Cc1cc(cc(c1)C(F)(F)F)[C@@H](C(=O)NCC(F)F)Nc2ccc3c(c2)CNC3"
    m_9, q_9, smi_9p = protonate_ligand_ph48(smi_9rm7)
    assert q_9 == 1
    assert "@" in smi_9p
    assert len(Chem.FindMolChiralCenters(m_9, includeUnassigned=False)) == 1


def test_protonate_ligand_ph48_empirical_gold_and_blind_distributions() -> None:
    """Verify empirical pH 4.8 protonation rates on Gold (~82-85% +1) and Blind-400 (~85-89%)."""
    processed_dir = REPO_ROOT / "data" / "processed"
    ldq = pl.read_parquet(processed_dir / "ligand_density_quality.parquet")
    gold = (
        ldq.filter(
            (pl.col("benchmark_tier") == "Gold_P4322_Benchmark")
            & pl.col("site").str.starts_with("Box 1")
            & pl.col("smiles").is_not_null()
            & (pl.col("heavy_atoms") <= 38)
        )
        .sort(["pdb_id", "ediam"], descending=[False, True])
        .unique(subset=["pdb_id"], keep="first")
    )
    gold_charges = [protonate_ligand_ph48(str(s))[1] for s in gold["smiles"].to_list()]
    gold_plus1_frac = sum(q == 1 for q in gold_charges) / len(gold_charges)
    assert 0.78 <= gold_plus1_frac <= 0.90

    blind = pl.read_parquet(processed_dir / "blinded_ligand_triage.parquet")
    blind_charges = [protonate_ligand_ph48(str(s))[1] for s in blind["smiles"].to_list()]
    blind_cationic_frac = sum(q >= 1 for q in blind_charges) / len(blind_charges)
    blind_plus1_frac = sum(q == 1 for q in blind_charges) / len(blind_charges)
    assert 0.80 <= blind_plus1_frac <= 0.90
    assert 0.85 <= blind_cationic_frac <= 0.92


def test_flag_special_chemotypes() -> None:
    """Verify chemotype flags: aldehyde, isatin, ketoamide, enone, acid, nitrile, I, stereo."""
    assert flag_special_chemotypes("O=Cc1ccccc1")["aldehyde"] is True
    assert flag_special_chemotypes("O=C1Nc2ccccc2C1=O")["alpha_ketoamide_or_isatin"] is True
    assert flag_special_chemotypes("CC(=O)C(=O)NC")["alpha_ketoamide_or_isatin"] is True
    assert flag_special_chemotypes("CC1=C(c2ccccc2)CCC1=O")["michael_acceptor"] is True
    assert flag_special_chemotypes("O=C(O)CCc1ccccc1")["carboxylic_acid"] is True
    assert flag_special_chemotypes("N#Cc1ccccc1")["nitrile"] is True
    assert flag_special_chemotypes("Ic1ccccc1")["iodine"] is True
    ch = flag_special_chemotypes("C[C@@H](F)Cl")
    assert ch["defined_stereocenters"] == 1
    assert ch["has_defined_stereocenters"] is True


def test_write_clean_pdbqt_from_amber_fixes_hd_hie_chains_and_waters(tmp_path: Path) -> None:
    """PDBQT drops C-H (merging charge), types HIP/HIE, restores A/B + res_map, and places HOH."""
    holo_dir = REPO_ROOT / "data" / "holo_library"
    clean_pdb = holo_dir / "receptors_154" / "7H2O.pdb"
    soak_pdb = holo_dir / "receptors_soak_ph48" / "7H2O.pdb"
    st_soak = gemmi.read_structure(str(soak_pdb))

    # Build a synthetic tleap-style Amber PDB (blank chain ID, sequential 1..195 numbering)
    # from the tracked protonated 7H2O heterodimer with HIP at B:47 and HIE at B:51.
    amber_st = gemmi.Structure()
    model = gemmi.Model(1)
    ch_out = gemmi.Chain(" ")
    seq = 1
    for ch_name in ("A", "B"):
        for res in st_soak[0][ch_name]:
            if res.name in ("ACE", "NME"):
                continue
            r = res.clone()
            r.seqid = gemmi.SeqId(seq, " ")
            if ch_name == "B" and res.seqid.num == 47:
                r.name = "HIP"
            elif ch_name == "B" and res.seqid.num == 51:
                r.name = "HIE"
                r.remove_atom("HD1", "\0")
                p_ne2 = np.array([r["NE2"][0].pos.x, r["NE2"][0].pos.y, r["NE2"][0].pos.z])
                p_cd2 = np.array([r["CD2"][0].pos.x, r["CD2"][0].pos.y, r["CD2"][0].pos.z])
                p_ce1 = np.array([r["CE1"][0].pos.x, r["CE1"][0].pos.y, r["CE1"][0].pos.z])
                out_vec = (p_ne2 - p_cd2) + (p_ne2 - p_ce1)
                out_vec /= float(np.linalg.norm(out_vec))
                he2 = gemmi.Atom()
                he2.name = "HE2"
                he2.element = gemmi.Element("H")
                he2.pos = gemmi.Position(*(p_ne2 + 1.01 * out_vec))
                r.add_atom(he2)
            ch_out.add_residue(r)
            seq += 1
    model.add_chain(ch_out)
    amber_st.add_model(model)

    amber_pdb = tmp_path / "7H2O_pH48_amber.pdb"
    amber_st.write_pdb(str(amber_pdb))

    # Build a matching synthetic Amber prmtop (CHARGE + BONDS_INC_HYDROGEN) to exercise
    # prmtop charge scaling, nonpolar C-H charge merging, and exact H-bond topology parsing.
    st_read = gemmi.read_structure(str(amber_pdb))
    flat: list[tuple[int, str, np.ndarray]] = []
    for ch in st_read[0]:
        for ri, r in enumerate(ch):
            for a in r:
                el = a.element.name.upper()
                flat.append((ri, el, np.array([a.pos.x, a.pos.y, a.pos.z], dtype=float)))

    q_electron = [0.10 if el == "H" else -0.05 for _, el, _ in flat]
    q_amber = [q * 18.2223 for q in q_electron]
    res_hvy: dict[int, list[int]] = {}
    for idx, (ri, el, _) in enumerate(flat):
        if el != "H":
            res_hvy.setdefault(ri, []).append(idx)

    bonds_h: list[int] = []
    expected_polar = 0
    expected_nonpolar = 0
    for idx, (ri, el, xyz) in enumerate(flat):
        if el == "H":
            _, parent_idx = min(
                (float(np.linalg.norm(xyz - flat[hv][2])), hv) for hv in res_hvy[ri]
            )
            bonds_h.extend((parent_idx * 3, idx * 3, 1))
            if flat[parent_idx][1] in ("N", "O", "S"):
                expected_polar += 1
            else:
                expected_nonpolar += 1

    prmtop = tmp_path / "7H2O_pH48.prmtop"
    prm_lines = ["%FLAG CHARGE", "%FORMAT(5E16.8)"]
    for i in range(0, len(q_amber), 5):
        prm_lines.append("".join(f"{val:16.8E}" for val in q_amber[i : i + 5]))
    prm_lines.extend(["%FLAG BONDS_INC_HYDROGEN", "%FORMAT(10I8)"])
    for i in range(0, len(bonds_h), 10):
        prm_lines.append("".join(f"{val:8d}" for val in bonds_h[i : i + 10]))
    prm_lines.append("%FLAG END")
    prmtop.write_text("\n".join(prm_lines) + "\n", encoding="utf-8")

    out_pdbqt = tmp_path / "7H2O_pH48_clean.pdbqt"
    res_map_path = tmp_path / "amber_res_map.json"
    summary = write_clean_pdbqt_from_amber(
        amber_pdb_path=amber_pdb,
        out_pdbqt_path=out_pdbqt,
        prmtop_path=prmtop,
        source_pdb_path=clean_pdb,
        res_map_path=res_map_path,
        # Tracked conserved crystallographic water sites W1 and W2 in the canonical 7H2O frame
        water_coords=[(-12.949, -2.280, -14.757), (-17.918, -10.818, -16.463)],
    )

    assert summary["n_polar_h"] == expected_polar == 327
    assert summary["n_nonpolar_h_dropped"] == expected_nonpolar == 1123
    # Verify HIP:ND1 & HIP:NE2 are both N; HIE:NE2 is N (not NA) and HIE:ND1 is NA
    assert summary["his_n_types"]["B:HIP47:ND1"] == "N"
    assert summary["his_n_types"]["B:HIP47:NE2"] == "N"
    assert summary["his_n_types"]["B:HIE51:NE2"] == "N"
    assert summary["his_n_types"]["B:HIE51:ND1"] == "NA"
    # Verify zero water H clashes < 2.0 A for conserved waters
    assert len(summary["water_min_clearances"]) == 2
    assert all(d >= 2.0 for d in summary["water_min_clearances"])

    # Verify chain preservation, zero nonpolar HD atoms, charge conservation, and amber_res_map.json
    pdbqt_lines = out_pdbqt.read_text(encoding="utf-8").splitlines()
    prot_atom_lines = [ln for ln in pdbqt_lines if ln.startswith("ATOM  ")]
    prot_chains = {ln[21] for ln in prot_atom_lines}
    assert prot_chains == {"A", "B"}
    hd_lines = [ln for ln in prot_atom_lines if ln.split()[-1] == "HD"]
    assert len(hd_lines) == expected_polar
    total_pdbqt_q = sum(float(ln.split()[-2]) for ln in prot_atom_lines)
    assert total_pdbqt_q == pytest.approx(sum(q_electron), abs=0.5)

    res_map = json.loads(res_map_path.read_text(encoding="utf-8"))
    assert res_map["by_amber"]["1"]["chain"] == "A"
    assert res_map["by_amber"]["1"]["resnum"] == 50
    assert res_map["by_amber"]["39"]["chain"] == "A"
    assert res_map["by_amber"]["39"]["resnum"] == 88
    assert res_map["by_amber"]["40"]["chain"] == "B"
    assert res_map["by_amber"]["40"]["resnum"] == 16
    assert res_map["by_amber"]["195"]["chain"] == "B"
    assert res_map["by_amber"]["195"]["resnum"] == 171

    # Verify mismatched prmtop atom count raises ValueError instead of silently shifting indices
    bad_prmtop = tmp_path / "truncated.prmtop"
    bad_prmtop.write_text("%FLAG CHARGE\n%FORMAT(5E16.8)\n  0.0  0.0\n%FLAG END\n")
    with pytest.raises(ValueError, match="prmtop atom count"):
        write_clean_pdbqt_from_amber(
            amber_pdb_path=amber_pdb,
            out_pdbqt_path=tmp_path / "should_fail.pdbqt",
            prmtop_path=bad_prmtop,
        )


# ---------------------------------------------------------------------------
# 4. validation/gates.py tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_DATA, reason="Requires local OpenBind raw mmCIF dataset")
def test_post_serialization_gate_passes_clean_and_catches_all_defect_modes(tmp_path: Path) -> None:
    """Gate passes clean 9RM7 and catches chiral, bond, numbering, symmetry, and format defects."""
    assert DATA_ROOT is not None
    files_dir = DATA_ROOT / "raw" / "openbind1_inputs" / "files"
    ref_29hn = files_dir / "pdb_000029hn.cif.gz"
    st9 = _load_structure(files_dir / "pdb_00009rm7.cif.gz")
    smi9 = "Cc1cc(cc(c1)C(F)(F)F)[C@@H](C(=O)NCC(F)F)Nc2ccc3c(c2)CNC3"
    mol9, _ = extract_ligand_mol_from_structure(st9, "A1JHL", smi9, auth_seq_id="202")

    # (1) Clean 3-chain PDB passes ALL 7 checks (including PoseBusters dock)
    good_pdb = tmp_path / "good_9rm7.pdb"
    _write_canonical_3chain_pdb(st9, mol9, good_pdb)
    res_good = run_post_serialization_gate(good_pdb, smi9, ref_29hn_cif=ref_29hn)
    assert res_good.passed is True, f"Unexpected failure: {res_good.errors}"
    assert res_good.format_ok is True
    assert res_good.connectivity_ok is True
    assert res_good.chirality_ok is True
    assert res_good.protein_bonds_ok is True
    assert res_good.symmetry_ok is True
    assert res_good.numbering_ok is True
    assert res_good.posebusters_ok is True

    # (2) Chiral inversion post-RemoveHs is caught
    mol_inv = Chem.Mol(mol9)
    conf_inv = mol_inv.GetConformer()
    for i in range(mol_inv.GetNumAtoms()):
        pt = conf_inv.GetAtomPosition(i)
        conf_inv.SetAtomPosition(i, (pt.x, pt.y, -pt.z))
    inv_pdb = tmp_path / "inv_9rm7.pdb"
    _write_canonical_3chain_pdb(st9, mol_inv, inv_pdb)
    res_inv = run_post_serialization_gate(
        inv_pdb, smi9, ref_29hn_cif=ref_29hn, run_posebusters=False
    )
    assert res_inv.passed is False
    assert res_inv.chirality_ok is False

    # (3) Flattened stereocenter post-RemoveHs (3 heavy-atom neighbors made coplanar with center)
    mol_flat = Chem.Mol(mol9)
    chiral_idx = Chem.FindMolChiralCenters(mol_flat, includeUnassigned=False)[0][0]
    conf_f = mol_flat.GetConformer()
    c_pt = conf_f.GetAtomPosition(chiral_idx)
    nbrs = [nb.GetIdx() for nb in mol_flat.GetAtomWithIdx(chiral_idx).GetNeighbors()]
    assert len(nbrs) == 3
    for nb_i in nbrs:
        p = conf_f.GetAtomPosition(nb_i)
        # Project all 3 neighbors onto the z = c_pt.z plane (coplanar -> flattened!)
        conf_f.SetAtomPosition(nb_i, (p.x, p.y, c_pt.z))
    ok_flat, msg_flat = check_heavy_atom_3d_chirality(mol_flat, smi9)
    assert ok_flat is False
    assert "FLAT/NONE" in msg_flat or "chirality_mismatch" in msg_flat

    # (4) Shattered covalent bonds (< 1.15 A and 1.80 A) are caught
    st_shatter = st9.clone()
    for ch in st_shatter[0]:
        for r in ch:
            if ch.name == "A" and r.seqid.num == 83 and r.name == "ASP":
                v = r["OD2"][0].pos - r["CG"][0].pos
                r["OD2"][0].pos = r["CG"][0].pos + v * (0.86 / v.length())
            if ch.name == "B" and r.seqid.num == 161 and r.name == "TYR":
                v = r["OH"][0].pos - r["CZ"][0].pos
                r["OH"][0].pos = r["CZ"][0].pos + v * (1.803 / v.length())
    ok_b, viols = check_protein_bond_integrity(st_shatter)
    assert ok_b is False
    assert len(viols) >= 2
    assert any("0.860A" in v for v in viols)
    assert any("1.803A" in v for v in viols)

    shatter_pdb = tmp_path / "shatter.pdb"
    _write_canonical_3chain_pdb(st_shatter, mol9, shatter_pdb)
    res_sh = run_post_serialization_gate(
        shatter_pdb, smi9, ref_29hn_cif=ref_29hn, run_posebusters=False
    )
    assert res_sh.passed is False
    assert res_sh.protein_bonds_ok is False
    assert res_sh.n_protein_bond_violations >= 2

    # (5) 1-based Boltz-2 residue numbering is rejected
    st_b2 = st9.clone()
    for ch in st_b2[0]:
        if ch.name in ("A", "B"):
            seq_i = 1
            for r in ch:
                if gemmi.find_tabulated_residue(r.name).is_amino_acid():
                    r.seqid = gemmi.SeqId(seq_i, " ")
                    seq_i += 1
    b2_pdb = tmp_path / "boltz2_1based.pdb"
    _write_canonical_3chain_pdb(st_b2, mol9, b2_pdb)
    res_b2 = run_post_serialization_gate(b2_pdb, smi9, ref_29hn_cif=ref_29hn, run_posebusters=False)
    assert res_b2.passed is False
    assert res_b2.numbering_ok is False

    # (6) Missing CONECT or duplicate LIG atom names fail format_ok
    no_con_pdb = tmp_path / "no_conect.pdb"
    _write_canonical_3chain_pdb(st9, mol9, no_con_pdb, include_conect=False)
    res_nc = run_post_serialization_gate(
        no_con_pdb, smi9, ref_29hn_cif=ref_29hn, run_posebusters=False
    )
    assert res_nc.format_ok is False

    dup_pdb = tmp_path / "dup_atoms.pdb"
    _write_canonical_3chain_pdb(st9, mol9, dup_pdb, duplicate_atom_name=True)
    res_dup = run_post_serialization_gate(
        dup_pdb, smi9, ref_29hn_cif=ref_29hn, run_posebusters=False
    )
    assert res_dup.format_ok is False

    # (7) P4_322 symmetry-mate clash (< 2.35 A) is caught: shift ligand onto a symmetry mate atom
    st29 = _load_structure(ref_29hn)
    st29.setup_cell_images()
    # Pick a protein atom from chain B and map it via non-identity symmetry operation 1
    sym_op = st29.cell.images[0]
    anchor_pos = st29[0]["B"][0]["CA"][0].pos
    frac = st29.cell.fractionalize(anchor_pos)
    sym_pos = st29.cell.orthogonalize(gemmi.Fractional(*sym_op.apply(frac)))
    mol_clash = Chem.Mol(mol9)
    conf_c = mol_clash.GetConformer()
    p0 = conf_c.GetAtomPosition(0)
    shift = np.array([sym_pos.x - p0.x, sym_pos.y - p0.y, sym_pos.z - p0.z])
    for i in range(mol_clash.GetNumAtoms()):
        pt = conf_c.GetAtomPosition(i)
        conf_c.SetAtomPosition(
            i, (pt.x + float(shift[0]), pt.y + float(shift[1]), pt.z + float(shift[2]))
        )
    clash_pdb = tmp_path / "sym_clash.pdb"
    _write_canonical_3chain_pdb(st29, mol_clash, clash_pdb)
    res_sym = run_post_serialization_gate(
        clash_pdb, smi9, ref_29hn_cif=ref_29hn, run_posebusters=False
    )
    assert res_sym.symmetry_ok is False
    assert res_sym.min_sym_dist is not None and res_sym.min_sym_dist < 2.35

    # (8) validate_submission_zip validates both valid and defective archives
    good_zip = tmp_path / "valid_submission.zip"
    with zipfile.ZipFile(good_zip, "w") as zf:
        zf.write(good_pdb, arcname="blind_challenge_001.pdb")
    ok_z, errs_z = validate_submission_zip(
        good_zip,
        expected_ids={"blind_challenge_001"},
        expected_ligand_smiles={"blind_challenge_001": smi9},
        run_full_gate=True,
        ref_29hn_cif=ref_29hn,
        run_posebusters=True,
    )
    assert ok_z is True and errs_z == []

    bad_zip = tmp_path / "bad_submission.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.write(shatter_pdb, arcname="blind_challenge_001.pdb")
    ok_bz, errs_bz = validate_submission_zip(
        bad_zip,
        expected_ids={"blind_challenge_001", "blind_challenge_002"},
        expected_ligand_smiles={"blind_challenge_001": smi9},
        run_full_gate=True,
        ref_29hn_cif=ref_29hn,
        run_posebusters=False,
    )
    assert ok_bz is False
    assert any("Missing 1 expected" in e for e in errs_bz)
    assert any("protein_bond_integrity_failed" in e for e in errs_bz)
