# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Falsifiable Go/No-Go tests for Reports #4 (CORE v2.2 & HIS51) and #5 (OST Parity & Gates).

Report #5 specifications:
  1. Resonance-aware BiSyRMSD & lDDT-PLI: 180-deg-flipped benzamidine, benzoate, and nitrobenzene
     yield exact ``0.0 A`` BiSyRMSD and ``1.0`` lDDT-PLI while mirror-inverted chiral benzamidine
     remains rejected at ``(20.0, 0.0)``; unrounded threshold checks in ``score_complex``.
  2. Tightened OST 2.12.0 10-JSON parity post exact ``gemmi.Position`` coordinate restoration:
     ``max |ΔBiSyRMSD| < 5e-6 A`` and ``max |ΔlDDT-PLI| < 1e-6`` (guarding against frozen-mask
     regressions).
  3. 5-permutation serial-order invariance across ``blind_challenge_015``, ``blind_challenge_107``,
     ``7H1W_A1AJT``, ``6KK4_DE0``, and ``7ZMI_IXJ`` (``A_nd``, pH 7.4 charged ranks, unmapped
     tautomer set) plus 3D sulfinate/phosphinate/sulfoxide ``Aut_res(G)`` counts.
  4. Hardened release gates: dual-topology ``1.55 A`` spurious contact rejection, exact
     ``n_ter == 2``, Proline-aware ``1.485 A`` peptide C-N pass vs non-Pro fail, ``omega=90 deg``
     hard-fail vs ``142 deg`` warn-only vs chain-break guard, reflected ``ILE/THR CB`` hard-fail,
     and full 27-col ``PoseBusters(config="redock")`` on ``7H2O`` and ``9RM7``.

Report #4 specifications:
  5. ``K_eff`` bounds, exact zero-RMSD infimum ``e^4/(1+e^4)``, ``8.368x`` sub-cutoff cleavage,
     and both non-PSD witnesses (3-pose deadzone/sigmoid triangle & 6-angle ``-CF3`` rotor vs PSD
     Haar Reynolds kernel).
  6. Replay determinism, ``a5_merge`` bounds, and ``max |Aut(G)| <= 12 < 512`` across Blind-400.
  7. Corrected Chow ``sigma=0.85 A`` floor strictly for ``r_idx > 0`` blocking ``372``-like lone
     outliers and same-seed OpenFold3 twins while protecting ``r_idx == 0`` (``#341``) and valid
     multi-seed ``r_idx > 0`` clusters with strictly additive telemetry.
  8. Smooth ``eps_cross`` eliminating the ``-0.4038`` ``10-vs-0 / 10-vs-1`` cliff and ``mscs_norm``
     std floor ``>= 0.50``.
  9. Opt-in ``--his51-state {hid,hip}`` assigning ``+1 HIP`` on 0-H ``B:HIS51`` while preserving
     neutral ``HID`` default for byte-exact replay.
"""

from __future__ import annotations

import csv
import json
import math
import random
import subprocess
import sys
from pathlib import Path
from typing import Any

import gemmi
import numpy as np
import pandas as pd
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Geometry import Point3D
from typer.testing import CliRunner

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import select_and_assemble as s3  # noqa: E402
from scienting.openbind1._resonance_core import (  # noqa: E402
    enumerate_resonance_automorphisms as core_enumerate_aut_res,
)
from scienting.openbind1.cli import app as cli_app  # noqa: E402
from scienting.openbind1.scoring import (  # noqa: E402
    compute_bisy_rmsd_and_lddt_pli,
    compute_lddt_lp,
    extract_ligand_mol_from_structure,
)
from scienting.openbind1.stage0_audit.resonance import (  # noqa: E402
    HARDENED_MAX_TAUTOMERS,
    HARDENED_MAX_TRANSFORMS,
    _enumerate_tautomers_unmapped,
    _protonate_ligand_ph74_mapped,
    classify_non_donor_acceptor_atoms,
)
from scienting.openbind1.triage import _load_structure  # noqa: E402
from scienting.openbind1.validation.gates import (  # noqa: E402
    _run_blind_posebusters_gate,
    _write_canonical_3chain_pdb,
    check_protein_bond_integrity,
    run_post_serialization_gate,
)

REC_7H2O = REPO_ROOT / "data" / "holo_library" / "receptors_154" / "7H2O.pdb"
REC_7H1T = REPO_ROOT / "data" / "holo_library" / "receptors_154" / "7H1T.pdb"
ALIGNED_S1_DIR = REPO_ROOT / "data" / "holo_library" / "aligned_s1_ligands"
BLINDED_CSV = REPO_ROOT / "data" / "triage" / "openbind-blind-challenge-1-TEST-BLINDED.csv"
HOLO_CATALOG_CSV = REPO_ROOT / "data" / "holo_library" / "s1_holo_catalog.csv"
E4_OST_DIR = REPO_ROOT / "data" / "benchmark_142" / "ost_parity"
TARGETS_142_CSV = REPO_ROOT / "data" / "benchmark_142" / "targets.csv"
UNSEEN17_CSV = REPO_ROOT / "data" / "benchmark_142" / "unseen17_manifest.csv"


def _locate_data_root() -> Path | None:
    candidates: list[Path] = [REPO_ROOT / "data"]
    try:
        common = subprocess.check_output(
            ["git", "rev-parse", "--git-common-dir"], text=True, stderr=subprocess.DEVNULL
        ).strip()
        if common:
            candidates.append(Path(common).resolve().parent / "data")
    except (OSError, subprocess.SubprocessError):
        pass
    for cand in candidates:
        if (cand / "raw" / "openbind1_inputs" / "files" / "pdb_00007h2o.cif.gz").exists():
            return cand
    return None


DATA_ROOT = _locate_data_root()
HAS_RAW_DATA = DATA_ROOT is not None


def _embed_3d_heavy(smiles: str, *, optimize: str = "mmff") -> Chem.Mol:
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None, f"Invalid SMILES: {smiles}"
    mh = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    params.useSmallRingTorsions = True
    params.numThreads = 1
    assert AllChem.EmbedMolecule(mh, params) >= 0
    if optimize == "mmff":
        AllChem.MMFFOptimizeMolecule(mh)
    elif optimize == "uff":
        AllChem.UFFOptimizeMolecule(mh)
    return Chem.RemoveAllHs(mh)


def _translate_mol_to_point(mol: Chem.Mol, target_xyz: np.ndarray) -> Chem.Mol:
    out = Chem.Mol(mol)
    conf = out.GetConformer()
    pts = np.array(
        [
            [conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z]
            for i in range(out.GetNumAtoms())
        ],
        dtype=np.float64,
    )
    shift = target_xyz - np.mean(pts, axis=0)
    for i in range(out.GetNumAtoms()):
        p = conf.GetAtomPosition(i)
        conf.SetAtomPosition(
            i, Point3D(float(p.x + shift[0]), float(p.y + shift[1]), float(p.z + shift[2]))
        )
    return out


def _set_peptide_omega_deg(chain: gemmi.Chain, prev_resseq: int, target_omega_deg: float) -> None:
    """Rigidly rotate the C-terminal tail from ``prev_resseq + 1`` about ``C(i)-N(i+1)``."""
    idx_prev = next(i for i, r in enumerate(chain) if r.seqid.num == prev_resseq)
    prev_res = chain[idx_prev]
    res = chain[idx_prev + 1]
    p1 = np.array([prev_res["CA"][0].pos.x, prev_res["CA"][0].pos.y, prev_res["CA"][0].pos.z])
    p2 = np.array([prev_res["C"][0].pos.x, prev_res["C"][0].pos.y, prev_res["C"][0].pos.z])
    p3 = np.array([res["N"][0].pos.x, res["N"][0].pos.y, res["N"][0].pos.z])
    p4 = np.array([res["CA"][0].pos.x, res["CA"][0].pos.y, res["CA"][0].pos.z])
    axis = p3 - p2
    axis /= np.linalg.norm(axis)

    b0 = p1 - p2
    b2 = p4 - p3
    v = b0 - np.dot(b0, axis) * axis
    w = b2 - np.dot(b2, axis) * axis
    cur_omega = math.degrees(math.atan2(float(np.dot(np.cross(axis, v), w)), float(np.dot(v, w))))
    delta_rad = math.radians(target_omega_deg - cur_omega)

    c = math.cos(delta_rad)
    s = math.sin(delta_rad)
    for r_idx in range(idx_prev + 1, len(chain)):
        for atom in chain[r_idx]:
            if r_idx == idx_prev + 1 and atom.name.strip() == "N":
                continue
            rel = np.array([atom.pos.x, atom.pos.y, atom.pos.z], dtype=np.float64) - p3
            rot = rel * c + np.cross(axis, rel) * s + axis * float(np.dot(axis, rel)) * (1.0 - c)
            new_p = p3 + rot
            atom.pos = gemmi.Position(float(new_p[0]), float(new_p[1]), float(new_p[2]))


def _make_synthetic_candidate(
    engine: str,
    pose_tag: str,
    coords: np.ndarray,
    *,
    cal_conf: float = 0.85,
    mscs: float = 10.0,
    sucos: float = 0.40,
    ifp: float = 2.0,
    tyr161_oh: np.ndarray | None = None,
    chiral_rebuilt: bool = False,
) -> dict[str, Any]:
    """Build a synthetic candidate dict compatible with ``score_and_rank_candidates_core``."""
    # Invert _calibrated_lig_confidence(protenix/openfold3): for 20 HA, lig_iptm in [0.60, 0.92]
    # maps linearly to cal_conf = (lig_iptm - 0.60) / 0.32 -> lig_iptm = 0.60 + 0.32 * cal_conf.
    # For openfold3, calibrated confidence uses bde_iptm/lig_iptm via the same piece-wise map.
    lig_iptm = 0.60 + 0.32 * float(cal_conf)
    conf_dict: dict[str, float] = (
        {} if engine == "a5_merge" else {"lig_iptm": lig_iptm, "bde_iptm": lig_iptm}
    )
    return {
        "engine": engine,
        "pose_tag": pose_tag,
        "coords_7h2o": np.asarray(coords, dtype=np.float64),
        "tyr161_oh_7h2o": (
            np.asarray(tyr161_oh, dtype=np.float64)
            if tyr161_oh is not None
            else np.array([10.0, 18.0, 17.0], dtype=np.float64)
        ),
        "e5": {"tyr161_state": "compact", "asp129_rotamer": "t"},
        "chiral_rebuilt": chiral_rebuilt,
        "stereo_ok": True,
        "in_s1": True,
        "symwall_ok": True,
        "mscs_pharm_mean": float(mscs),
        "sucos": float(sucos),
        "s1_ifp_score": float(ifp),
        "conf": conf_dict,
    }


# ---------------------------------------------------------------------------
# Report #5 Spec 1 — Resonance-Aware BiSyRMSD & Chiral Inversion Penalty
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "smiles", "swap_pair"),
    [
        ("protonated_benzamidine", "NC(=[NH2+])c1ccccc1", (0, 2)),
        ("neutral_benzamidine", "NC(=N)c1ccccc1", (0, 2)),
        ("benzoate_carboxylate", "O=C([O-])c1ccccc1", (0, 2)),
        ("nitrobenzene", "O=[N+]([O-])c1ccccc1", (0, 2)),
        ("methylguanidinium", "CNC(=[NH2+])N", (3, 4)),
    ],
)
def test_scoring_benzamidine_180_flip_zero_bisyrmsd(
    name: str, smiles: str, swap_pair: tuple[int, int]
) -> None:
    """Report #5 Spec 1: 180-deg resonance flips yield 0.0 A BiSyRMSD and 1.0 lDDT-PLI."""
    st_rec = _load_structure(REC_7H2O)
    # Place ligand near the S1 binding pocket center (near 7H2O_UWD centroid)
    uwd = Chem.SDMolSupplier(str(ALIGNED_S1_DIR / "7H2O_UWD.sdf"), removeHs=True, sanitize=True)[0]
    assert uwd is not None
    uwd_conf = uwd.GetConformer()
    pocket_center = np.mean(
        [
            [
                uwd_conf.GetAtomPosition(i).x,
                uwd_conf.GetAtomPosition(i).y,
                uwd_conf.GetAtomPosition(i).z,
            ]
            for i in range(uwd.GetNumAtoms())
        ],
        axis=0,
    )

    ref_mol = _translate_mol_to_point(_embed_3d_heavy(smiles), pocket_center)
    pred_mol = Chem.Mol(ref_mol)
    idx_a, idx_b = swap_pair
    conf_p = pred_mol.GetConformer()
    pa = conf_p.GetAtomPosition(idx_a)
    pb = conf_p.GetAtomPosition(idx_b)
    assert pa.Distance(pb) > 2.0, f"{name}: expected separated resonant partners"
    conf_p.SetAtomPosition(idx_a, pb)
    conf_p.SetAtomPosition(idx_b, pa)

    bisy, pli = compute_bisy_rmsd_and_lddt_pli(st_rec, ref_mol, st_rec, pred_mol)
    assert bisy == 0.0, f"{name}: expected 0.0 A BiSyRMSD on resonance flip, got {bisy}"
    assert pli == 1.0, f"{name}: expected 1.0 lDDT-PLI on resonance flip, got {pli}"


def test_scoring_mirror_inverted_chiral_benzamidine_rejected() -> None:
    """Report #5 Spec 1: mirror-inverted chiral benzamidine strictly returns (20.0, 0.0)."""
    st_rec = _load_structure(REC_7H2O)
    smi_chiral = "NC(=[NH2+])c1ccc([C@H](O)C)cc1"
    ref_mol = _embed_3d_heavy(smi_chiral)
    inv_mol = Chem.Mol(ref_mol)
    conf = inv_mol.GetConformer()
    for i in range(inv_mol.GetNumAtoms()):
        p = conf.GetAtomPosition(i)
        conf.SetAtomPosition(i, Point3D(p.x, p.y, -p.z))

    bisy, pli = compute_bisy_rmsd_and_lddt_pli(st_rec, ref_mol, st_rec, inv_mol)
    assert (bisy, pli) == (20.0, 0.0)


# ---------------------------------------------------------------------------
# Report #5 Spec 2 — Tightened OST 2.12.0 10-JSON Parity (< 5e-6 A, < 1e-6)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_RAW_DATA, reason="Requires local OpenBind raw mmCIF dataset")
def test_ost_10_parity_tightened_post_exact_coords() -> None:
    """Report #5 Spec 2: Exact gemmi coords tighten 10-JSON OST 2.12.0 parity 30x/69x."""
    assert DATA_ROOT is not None
    ost_paths = sorted(E4_OST_DIR.glob("*_ost.json"))
    assert len(ost_paths) == 10

    smi_map: dict[str, str] = {}
    for _, row in pd.read_csv(TARGETS_142_CSV).iterrows():
        smi_map[str(row["target_id"])] = str(row["smiles"])
    for _, row in pd.read_csv(UNSEEN17_CSV).iterrows():
        smi_map[str(row["entry_id"])] = str(row["canonical_smiles"])

    st_7h2o = _load_structure(REC_7H2O)
    max_diff_bisy = 0.0
    max_diff_pli = 0.0
    max_diff_lp = 0.0

    for ost_path in ost_paths:
        entry_id = ost_path.name.removesuffix("_ost.json")
        pdb_id, comp_id = entry_id.split("_", 1)
        ost_data = json.loads(ost_path.read_text(encoding="utf-8"))
        ost_bisy = float(ost_data["rmsd"]["assigned_scores"][0]["score"])
        ost_lp = float(ost_data["rmsd"]["assigned_scores"][0]["lddt_lp"])
        ost_pli = float(ost_data["lddt_pli"]["assigned_scores"][0]["score"])

        cif_path = (
            DATA_ROOT / "raw" / "openbind1_inputs" / "files" / f"pdb_0000{pdb_id.lower()}.cif.gz"
        )
        ref_st = _load_structure(cif_path)
        ref_mol, _ = extract_ligand_mol_from_structure(ref_st, comp_id, smi_map[entry_id])
        pred_mol = Chem.MolFromMolFile(str(ALIGNED_S1_DIR / f"{entry_id}.sdf"), removeHs=True)
        assert pred_mol is not None

        bisy, pli = compute_bisy_rmsd_and_lddt_pli(
            ref_st, ref_mol, st_7h2o, pred_mol, bs_radius=4.0
        )
        lp = compute_lddt_lp(ref_st, st_7h2o, ref_mol=ref_mol, bs_radius=4.0)

        max_diff_bisy = max(max_diff_bisy, abs(bisy - ost_bisy))
        max_diff_pli = max(max_diff_pli, abs(pli - ost_pli))
        max_diff_lp = max(max_diff_lp, abs(lp - ost_lp))

    assert max_diff_bisy < 5e-6, f"OST BiSyRMSD drift {max_diff_bisy:.3e} >= 5e-6 A"
    assert max_diff_pli < 1e-6, f"OST lDDT-PLI drift {max_diff_pli:.3e} >= 1e-6"
    assert max_diff_lp < 1e-6, f"OST LDDT-LP drift {max_diff_lp:.3e} >= 1e-6"


# ---------------------------------------------------------------------------
# Report #5 Spec 3 — 5-Permutation Serial-Order Invariance & 3D Sulfinate
# ---------------------------------------------------------------------------


def test_resonance_serial_order_invariance_and_3d_sulfinate() -> None:
    """Report #5 Spec 3: 5-perm invariance on 5 ZIKV ligands + 3D sulfinate/phosphinate."""
    assert HARDENED_MAX_TAUTOMERS == 128
    assert HARDENED_MAX_TRANSFORMS == 256

    # (a) 3D stale ChiralTag fix on pyramidal sulfinate & phosphinate while keeping sulfoxide chiral
    for label, smi, expected_aut in (
        ("phenylsulfinate_3d", "O=S([O-])c1ccccc1", 4),
        ("asymmetric_phosphinate_3d", "CCP(=O)([O-])c1ccccc1", 4),
        ("chiral_sulfoxide_3d", "C[S@](=O)c1ccccc1", 2),
    ):
        mol_3d = _embed_3d_heavy(smi, optimize="uff")
        perms = core_enumerate_aut_res(mol_3d, mol_3d)
        assert len(perms) == expected_aut, (
            f"{label}: expected |Aut_res|={expected_aut}, got {len(perms)}"
        )

    # (b) 5-permutation serial-order invariance across all 5 audit ligands
    target_smis: dict[str, str] = {}
    with BLINDED_CSV.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            tid = str(row.get("Molecule_Name") or "").strip()
            if tid in ("blind_challenge_015", "blind_challenge_107"):
                target_smis[tid] = str(row["SMILES"]).strip()
    with HOLO_CATALOG_CSV.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            eid = str(row.get("entry_id") or "").strip()
            if eid in ("7H1W_A1AJT", "6KK4_DE0", "7ZMI_IXJ"):
                target_smis[eid] = str(row["canonical_smiles"]).strip()
    assert set(target_smis) == {
        "blind_challenge_015",
        "blind_challenge_107",
        "7H1W_A1AJT",
        "6KK4_DE0",
        "7ZMI_IXJ",
    }

    def _canonical_tautomer_set(tauts: list[Chem.Mol]) -> list[str]:
        out: set[str] = set()
        for t in tauts:
            tc = Chem.Mol(t)
            for atom in tc.GetAtoms():
                atom.SetAtomMapNum(0)
            out.add(Chem.MolToSmiles(tc, isomericSmiles=True, canonical=True))
        return sorted(out)

    def _fingerprint(smi: str) -> tuple[list[int], list[int], list[str], bool]:
        mc, a_nd = classify_non_donor_acceptor_atoms(smi)
        ranks_mc = list(Chem.CanonicalRankAtoms(mc, breakTies=False))
        and_ranks = sorted(ranks_mc[i] for i in a_nd)

        parsed = Chem.MolFromSmiles(smi)
        assert parsed is not None
        mp = Chem.RemoveAllHs(parsed)
        for idx, atom in enumerate(mp.GetAtoms(), start=1):
            atom.SetAtomMapNum(idx)
        p74 = _protonate_ligand_ph74_mapped(mp)
        unm = Chem.Mol(mp)
        for atom in unm.GetAtoms():
            atom.SetAtomMapNum(0)
        ranks_mp = list(Chem.CanonicalRankAtoms(unm, breakTies=False))
        chg_ranks = sorted(
            ranks_mp[a.GetAtomMapNum() - 1]
            for a in p74.GetAtoms()
            if a.GetFormalCharge() != 0 and a.GetAtomMapNum() >= 1
        )
        tauts, _, completed = _enumerate_tautomers_unmapped(p74)
        return and_ranks, chg_ranks, _canonical_tautomer_set(tauts), completed

    rng = random.Random(2026)
    for tid, smi in sorted(target_smis.items()):
        m0 = Chem.RemoveAllHs(Chem.MolFromSmiles(smi))
        n = m0.GetNumAtoms()
        base = _fingerprint(smi)
        for perm_idx in range(5):
            order = list(range(n - 1, -1, -1)) if perm_idx == 0 else rng.sample(range(n), n)
            perm_mol = Chem.RenumberAtoms(m0, order)
            perm_smi = Chem.MolToSmiles(perm_mol, isomericSmiles=True, canonical=False)
            got = _fingerprint(perm_smi)
            assert got == base, f"{tid} perm {perm_idx} flipped: {got[:2]} vs {base[:2]}"
        if tid == "7ZMI_IXJ":
            assert base[3] is True, "7ZMI_IXJ should complete unmapped tautomer enumeration"
        if tid == "6KK4_DE0":
            assert base[3] is False and len(base[2]) == HARDENED_MAX_TAUTOMERS


# ---------------------------------------------------------------------------
# Report #5 Spec 4 — Dual-Topology, TER==2, Peptide/Omega/CB & Redock-27
# ---------------------------------------------------------------------------


def test_gates_dual_topology_redock27_peptide_omega_cb(tmp_path: Path) -> None:
    """Report #5 Spec 4: Dual-topology 1.55 A contact, TER==3, Pro/non-Pro, omega, CB & redock."""
    st_7h2o = _load_structure(REC_7H2O)
    mol_uwd = Chem.SDMolSupplier(
        str(ALIGNED_S1_DIR / "7H2O_UWD.sdf"), removeHs=True, sanitize=True
    )[0]
    assert mol_uwd is not None
    smi_uwd = Chem.MolToSmiles(mol_uwd, isomericSmiles=True, canonical=True)

    # (i) Clean 7H2O_UWD passes full 27-col PoseBusters(config="redock") gate
    clean_pdb = tmp_path / "clean_7h2o.pdb"
    _write_canonical_3chain_pdb(st_7h2o, mol_uwd, clean_pdb)
    res_clean = run_post_serialization_gate(clean_pdb, smi_uwd, run_posebusters=True)
    assert res_clean.passed is True, f"Clean 7H2O failed hardened gate: {res_clean.errors}"
    assert res_clean.posebusters_ok is True
    assert res_clean.details.get("posebusters_config") == "redock"

    # Also verify _run_blind_posebusters_gate runs all 27 non-RMSD redock checks
    ok_blind, n_pass_blind, fails_blind = _run_blind_posebusters_gate(
        mol_uwd, smi_uwd, REC_7H2O, check_symmetry_clearance=True
    )
    assert ok_blind is True, f"Blind redock gate failed on clean 7H2O: {fails_blind}"
    assert n_pass_blind >= 30, f"Expected >=27 redock + 3 extra checks, got {n_pass_blind}"

    # Verify CLI --help reflects redock (27 non-RMSD checks)
    cli_res = CliRunner().invoke(cli_app, ["verify", "--help"])
    assert cli_res.exit_code == 0
    assert "redock" in cli_res.stdout and "27" in cli_res.stdout

    # (ii) Inject 1.55 A spurious non-bonded C..C contact (terminal methyl C7..C8) while keeping
    # covalent C7-N6 intact and valid flavor=4 CONECT -> CONECT passes, proximityBonding fails!
    mol_pinch = Chem.Mol(mol_uwd)
    conf_p = mol_pinch.GetConformer()
    p6 = np.array(conf_p.GetAtomPosition(6), dtype=np.float64)  # N6
    p7 = np.array(conf_p.GetAtomPosition(7), dtype=np.float64)  # terminal methyl C7 (bonded to N6)
    p8 = np.array(conf_p.GetAtomPosition(8), dtype=np.float64)  # CH2 C8 (bonded to N6, not C7)
    d67 = float(np.linalg.norm(p7 - p6))
    d68 = float(np.linalg.norm(p8 - p6))
    # Place C7 in the (N6, C8, C7) plane at distance d67 from N6 and 1.55 A from C8
    e1 = (p8 - p6) / d68
    v_perp = (p7 - p6) - float(np.dot(p7 - p6, e1)) * e1
    e2 = v_perp / np.linalg.norm(v_perp)
    x_proj = (d67**2 + d68**2 - 1.55**2) / (2.0 * d68)
    y_proj = math.sqrt(max(0.0, d67**2 - x_proj**2))
    p7_new = p6 + x_proj * e1 + y_proj * e2
    assert float(np.linalg.norm(p7_new - p8)) == pytest.approx(1.55, abs=1e-6)
    conf_p.SetAtomPosition(7, Point3D(*p7_new.tolist()))
    pinch_pdb = tmp_path / "pinch_155.pdb"
    _write_canonical_3chain_pdb(st_7h2o, mol_pinch, pinch_pdb)
    res_pinch = run_post_serialization_gate(pinch_pdb, smi_uwd, run_posebusters=False)
    assert res_pinch.passed is False
    assert res_pinch.connectivity_ok is False
    assert any("proximity_bonding_mismatch" in e for e in res_pinch.errors)
    assert not any(e.startswith("connectivity_mismatch:") for e in res_pinch.errors)

    # (iii) Extra TER record (n_ter == 3) -> fails format_ok
    ter3_lines = clean_pdb.read_text(encoding="utf-8").splitlines()
    ter3_lines.insert(-1, "TER")
    ter3_pdb = tmp_path / "ter3.pdb"
    ter3_pdb.write_text("\n".join(ter3_lines) + "\n", encoding="utf-8")
    res_ter3 = run_post_serialization_gate(ter3_pdb, smi_uwd, run_posebusters=False)
    assert res_ter3.passed is False
    assert res_ter3.format_ok is False
    assert any("exact_2_TER_records_required" in e for e in res_ter3.errors)

    # (iv) Proline-aware peptide C-N: 1.485 A passes Pro (dev=0.144, 5sigma warn), fails non-Pro
    st_pro = gemmi.read_structure(str(REC_7H1T))
    ch_b_pro = st_pro[0]["B"]
    pro_pair = next(
        (ch_b_pro[i], ch_b_pro[i + 1])
        for i in range(len(ch_b_pro) - 1)
        if ch_b_pro[i + 1].name == "PRO" and ch_b_pro[i + 1].seqid.num == ch_b_pro[i].seqid.num + 1
    )
    c_pos = pro_pair[0]["C"][0].pos
    n_pos = pro_pair[1]["N"][0].pos
    dv = np.array([n_pos.x - c_pos.x, n_pos.y - c_pos.y, n_pos.z - c_pos.z], dtype=np.float64)
    dv = dv / np.linalg.norm(dv) * 1.485
    pro_pair[1]["N"][0].pos = gemmi.Position(c_pos.x + dv[0], c_pos.y + dv[1], c_pos.z + dv[2])
    pro_warns: list[str] = []
    ok_pro, viols_pro = check_protein_bond_integrity(st_pro, warnings_out=pro_warns)
    assert ok_pro is True, f"Proline 1.485 A (dev=0.144) should pass, got {viols_pro}"
    assert any("C-N_gt_5sigma" in w for w in pro_warns)

    st_nonpro = gemmi.read_structure(str(REC_7H1T))
    r76 = next(r for r in st_nonpro[0]["B"] if r.seqid.num == 76)
    r77 = next(r for r in st_nonpro[0]["B"] if r.seqid.num == 77)
    assert r77.name != "PRO"
    c76 = r76["C"][0].pos
    n77 = r77["N"][0].pos
    dv2 = np.array([n77.x - c76.x, n77.y - c76.y, n77.z - c76.z], dtype=np.float64)
    dv2 = dv2 / np.linalg.norm(dv2) * 1.485
    r77["N"][0].pos = gemmi.Position(c76.x + dv2[0], c76.y + dv2[1], c76.z + dv2[2])
    ok_nonpro, viols_nonpro = check_protein_bond_integrity(st_nonpro)
    assert ok_nonpro is False
    assert any("1.485A" in v and "dev=0.156A" in v for v in viols_nonpro)

    # Also verify zero false positives across tracked native ZIKV receptors
    for rec_name in ("7H2O", "7H1T", "7I9N", "7HP2", "7H29", "9RM4"):
        rec_p = REPO_ROOT / "data" / "holo_library" / "receptors_154" / f"{rec_name}.pdb"
        if rec_p.is_file():
            ok_nat, viols_nat = check_protein_bond_integrity(gemmi.read_structure(str(rec_p)))
            assert ok_nat is True, f"Native crystal {rec_name} falsely flagged: {viols_nat}"

    # (v) Backbone omega: 90 deg hard-fails, cis non-Pro hard-fails, 142 deg warns only, break skips
    st_om90 = gemmi.read_structure(str(REC_7H1T))
    _set_peptide_omega_deg(st_om90[0]["B"], 76, 90.0)
    ok_90, viols_90 = check_protein_bond_integrity(st_om90)
    assert ok_90 is False and any("severe_twisted_omega" in v for v in viols_90)

    st_cis = gemmi.read_structure(str(REC_7H1T))
    _set_peptide_omega_deg(st_cis[0]["B"], 76, 10.0)
    ok_cis, viols_cis = check_protein_bond_integrity(st_cis)
    assert ok_cis is False and any("cis_nonpro_omega" in v for v in viols_cis)

    st_om142 = gemmi.read_structure(str(REC_7H1T))
    _set_peptide_omega_deg(st_om142[0]["B"], 76, 142.0)
    warns_142: list[str] = []
    ok_142, viols_142 = check_protein_bond_integrity(st_om142, warnings_out=warns_142)
    assert ok_142 is True, f"omega=142 deg should warn only, got viols={viols_142}"
    assert any("twisted_omega" in w for w in warns_142)

    # Chain-break guard (d_pep = 4.92 A > 2.0 A must NOT emit spurious severe_twisted_omega)
    st_brk = gemmi.read_structure(str(REC_7H1T))
    rb76 = next(r for r in st_brk[0]["B"] if r.seqid.num == 76)
    rb77 = next(r for r in st_brk[0]["B"] if r.seqid.num == 77)
    cb76 = rb76["C"][0].pos
    nb77 = rb77["N"][0].pos
    dv_b = np.array([nb77.x - cb76.x, nb77.y - cb76.y, nb77.z - cb76.z], dtype=np.float64)
    dv_b = dv_b / np.linalg.norm(dv_b) * 4.92
    rb77["N"][0].pos = gemmi.Position(cb76.x + dv_b[0], cb76.y + dv_b[1], cb76.z + dv_b[2])
    _set_peptide_omega_deg(st_brk[0]["B"], 76, 90.0)
    ok_brk, viols_brk = check_protein_bond_integrity(st_brk)
    assert ok_brk is False
    assert any("peptide" in v for v in viols_brk)
    assert not any("severe_twisted_omega" in v for v in viols_brk)

    # (vi) Reflected ILE CB and THR CB diastereomers hard-fail
    st_ile = gemmi.read_structure(str(REC_7H1T))
    r_ile = next(r for r in st_ile[0]["B"] if r.name == "ILE")
    p_ca = np.array([r_ile["CA"][0].pos.x, r_ile["CA"][0].pos.y, r_ile["CA"][0].pos.z])
    p_cb = np.array([r_ile["CB"][0].pos.x, r_ile["CB"][0].pos.y, r_ile["CB"][0].pos.z])
    p_cg1 = np.array([r_ile["CG1"][0].pos.x, r_ile["CG1"][0].pos.y, r_ile["CG1"][0].pos.z])
    p_cg2 = np.array([r_ile["CG2"][0].pos.x, r_ile["CG2"][0].pos.y, r_ile["CG2"][0].pos.z])
    nrm_ile = np.cross(p_ca - p_cb, p_cg1 - p_cb)
    nrm_ile /= np.linalg.norm(nrm_ile)
    cg2_ref = p_cg2 - 2.0 * np.dot(p_cg2 - p_cb, nrm_ile) * nrm_ile
    r_ile["CG2"][0].pos = gemmi.Position(*cg2_ref.tolist())
    ok_ile, viols_ile = check_protein_bond_integrity(st_ile)
    assert ok_ile is False and any("allo_ILE_CB_inversion" in v for v in viols_ile)

    st_thr = gemmi.read_structure(str(REC_7H1T))
    r_thr = next(r for r in st_thr[0]["B"] if r.name == "THR")
    pt_ca = np.array([r_thr["CA"][0].pos.x, r_thr["CA"][0].pos.y, r_thr["CA"][0].pos.z])
    pt_cb = np.array([r_thr["CB"][0].pos.x, r_thr["CB"][0].pos.y, r_thr["CB"][0].pos.z])
    pt_og1 = np.array([r_thr["OG1"][0].pos.x, r_thr["OG1"][0].pos.y, r_thr["OG1"][0].pos.z])
    pt_cg2 = np.array([r_thr["CG2"][0].pos.x, r_thr["CG2"][0].pos.y, r_thr["CG2"][0].pos.z])
    nrm_thr = np.cross(pt_og1 - pt_cb, pt_ca - pt_cb)
    nrm_thr /= np.linalg.norm(nrm_thr)
    thr_cg2_ref = pt_cg2 - 2.0 * np.dot(pt_cg2 - pt_cb, nrm_thr) * nrm_thr
    r_thr["CG2"][0].pos = gemmi.Position(*thr_cg2_ref.tolist())
    ok_thr, viols_thr = check_protein_bond_integrity(st_thr)
    assert ok_thr is False and any("allo_THR_CB_inversion" in v for v in viols_thr)


@pytest.mark.skipif(not HAS_RAW_DATA, reason="Requires local OpenBind raw mmCIF dataset")
def test_gates_redock27_passes_on_chiral_9rm7(tmp_path: Path) -> None:
    """Report #5 Spec 4 (chiral crystal): 27-col redock passes on chiral 9RM7 (no 2D bug)."""
    assert DATA_ROOT is not None
    files_dir = DATA_ROOT / "raw" / "openbind1_inputs" / "files"
    ref_29hn = files_dir / "pdb_000029hn.cif.gz"
    st9 = _load_structure(files_dir / "pdb_00009rm7.cif.gz")
    smi9 = "Cc1cc(cc(c1)C(F)(F)F)[C@@H](C(=O)NCC(F)F)Nc2ccc3c(c2)CNC3"
    mol9, _ = extract_ligand_mol_from_structure(st9, "A1JHL", smi9, auth_seq_id="202")

    pdb9 = tmp_path / "9rm7_redock27.pdb"
    _write_canonical_3chain_pdb(st9, mol9, pdb9)
    res9 = run_post_serialization_gate(pdb9, smi9, ref_29hn_cif=ref_29hn, run_posebusters=True)
    assert res9.passed is True, f"9RM7 failed 27-col redock gate: {res9.errors}"
    assert res9.posebusters_ok is True
    assert res9.details.get("posebusters_config") == "redock"


# ---------------------------------------------------------------------------
# Report #4 Spec 1 — K_eff Infimum, Attenuation & Non-PSD Witnesses
# ---------------------------------------------------------------------------


def test_core_v22_keff_bounds_infimum_and_non_psd_witnesses() -> None:
    """Report #4: K_eff exact zero-RMSD infimum e^4/(1+e^4), 8.368x cleavage, & non-PSD proofs."""

    def k_eff(d_ha: float, d_oh: float) -> float:
        g = math.exp(-(d_ha * d_ha) / (2.0 * s3.CORE_SIGMA_A * s3.CORE_SIGMA_A))
        return g * s3.compute_tyr161_concordance_weight(d_oh, d_ha)

    # Exact zero-RMSD infimum: e^4 / (1 + e^4) = 0.982014
    expected_inf = math.exp(4.0) / (1.0 + math.exp(4.0))
    assert k_eff(0.0, 100.0) == pytest.approx(expected_inf, abs=1e-6)
    assert k_eff(0.0, 0.0) == pytest.approx(1.0, abs=1e-12)

    # Sub-cutoff 1.50 A cleavage: G = 0.60653 -> K_eff(1.50, 1.80) = 0.07248 (8.368x drop)
    g_150 = math.exp(-(1.50**2) / (2.0 * 1.50**2))
    k_150_180 = k_eff(1.50, 1.80)
    assert k_150_180 == pytest.approx(0.07248, abs=1e-4)
    assert (g_150 / k_150_180) == pytest.approx(8.368, abs=1e-2)

    # Non-PSD Witness 1: 3-pose deadzone/sigmoid witness on w_tyr([0.0, 0.4, 0.8]) and 3D poses
    pts_1d = [0.0, 0.4, 0.8]
    k_wtyr = np.ones((3, 3), dtype=np.float64)
    for i in range(3):
        for j in range(i + 1, 3):
            ex = max(0.0, abs(pts_1d[i] - pts_1d[j]) - 0.40)
            k_wtyr[i, j] = k_wtyr[j, i] = math.exp(-0.5 * (ex / 0.35) ** 2)
    assert float(np.min(np.linalg.eigvalsh(k_wtyr))) < -0.15

    # Full K_eff 3-pose non-PSD witness (verified lambda_min = -0.157477 < -0.15)
    p_lig = np.array([[0.0, 0.0, 0.0], [0.4375, 0.0, 0.0], [-0.9143, 0.0, 0.0]], dtype=np.float64)
    q_oh = np.array([[0.0, 0.0, 0.0], [-0.7307, 0.0, 0.0], [0.4668, 0.0, 0.0]], dtype=np.float64)
    k_3pose = np.ones((3, 3), dtype=np.float64)
    for i in range(3):
        for j in range(i + 1, 3):
            k_3pose[i, j] = k_3pose[j, i] = k_eff(
                float(np.linalg.norm(p_lig[i] - p_lig[j])),
                float(np.linalg.norm(q_oh[i] - q_oh[j])),
            )
    assert float(np.min(np.linalg.eigvalsh(k_3pose))) < -0.15

    # Non-PSD Witness 2: 6-angle -CF3 rotor (r=1.26 A, sigma=1.50 A) quotient vs PSD Haar Reynolds
    radius = 1.26
    sigma = s3.CORE_SIGMA_A
    angles = [k * (2.0 * math.pi / 3.0) / 6.0 for k in range(6)]
    rotor_coords = [
        np.array(
            [
                [
                    radius * math.cos(th + 2.0 * math.pi * m / 3.0),
                    radius * math.sin(th + 2.0 * math.pi * m / 3.0),
                    0.0,
                ]
                for m in range(3)
            ],
            dtype=np.float64,
        )
        for th in angles
    ]
    perms_s3 = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]]
    k_quot = np.ones((6, 6), dtype=np.float64)
    k_haar = np.zeros((6, 6), dtype=np.float64)
    for i in range(6):
        for j in range(6):
            msds = [
                float(np.mean(np.sum((rotor_coords[i] - rotor_coords[j][p]) ** 2, axis=1)))
                for p in perms_s3
            ]
            k_quot[i, j] = math.exp(-min(msds) / (2.0 * sigma * sigma))
            k_haar[i, j] = float(np.mean([math.exp(-m / (2.0 * sigma * sigma)) for m in msds]))
    assert float(np.min(np.linalg.eigvalsh(k_quot))) < -0.10
    assert float(np.min(np.linalg.eigvalsh(k_haar))) >= -1e-12


# ---------------------------------------------------------------------------
# Report #4 Spec 2 — Replay Default, A5 Handicap & Blind-400 |Aut(G)| Bound
# ---------------------------------------------------------------------------


def test_core_v22_replay_default_and_a5_invariants() -> None:
    """Report #4: Default mode emits zero hardened keys, keeps a5_merge cap, and max |Aut| <= 12."""
    autos = np.array([[0, 1, 2]], dtype=np.int64)
    base_xyz = np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [0.0, 1.5, 0.0]], dtype=np.float64)
    cands = [
        _make_synthetic_candidate("protenix", f"t__seed_{100 + k}__sample_0", base_xyz)
        for k in range(5)
    ] + [
        _make_synthetic_candidate("openfold3", f"t__seed_{200 + k}__sample_1", base_xyz)
        for k in range(5)
    ]
    cands.append(_make_synthetic_candidate("a5_merge", "a5_2frag_merge", base_xyz))

    ranked, diag = s3.score_and_rank_candidates_core(cands, autos, a5_coords=base_xyz)
    assert "core_v22_hardened" not in diag
    assert all("core_excl_085" not in c for c in ranked)

    a5_row = next(c for c in ranked if c["engine"] == "a5_merge")
    assert a5_row["cal_conf"] == pytest.approx(0.50, abs=1e-6)
    assert a5_row["a5_agree_score"] == pytest.approx(a5_row["core_score"], abs=1e-6)

    # Verify max |Aut(G)| <= 12 < 512 across all 400 Blind-400 ligands
    max_aut = 0
    with BLINDED_CSV.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            smi = str(row.get("SMILES") or "").strip()
            if not smi:
                continue
            ref = Chem.RemoveAllHs(Chem.MolFromSmiles(smi))
            n_aut = len(
                ref.GetSubstructMatches(ref, uniquify=False, useChirality=False, maxMatches=512)
            )
            max_aut = max(max_aut, n_aut)
    assert 1 <= max_aut <= 12 < 512


# ---------------------------------------------------------------------------
# Report #4 Spec 3 — Chow sigma=0.85 A Floor (372 & Twins vs 341 & Valid)
# ---------------------------------------------------------------------------


def test_core_v22_chow_sigma085_blocks_372_and_twins_keeps_341_and_valid_clusters() -> None:
    """Report #4: Chow floor blocks 372-like outlier & OF3 twin at r>0, keeps r=0 & valid r>0."""
    autos = np.array([[0, 1, 2]], dtype=np.int64)
    origin = np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [0.0, 1.5, 0.0]], dtype=np.float64)
    shift_189 = origin + np.array([1.89, 0.0, 0.0], dtype=np.float64)
    shift_189_twin = shift_189 + np.array([0.30, 0.0, 0.0], dtype=np.float64)

    # (a) 372-like pool: 19 tight poses at origin + 1 lone fringe pose at 1.89 A
    pool_372 = [
        _make_synthetic_candidate("protenix", f"t__seed_{100 + k}__sample_0", origin)
        for k in range(10)
    ] + [
        _make_synthetic_candidate(
            "openfold3",
            f"t__seed_{200 + (k // 2)}__sample_{(k % 2) + 1}",
            origin if k < 9 else shift_189,
            cal_conf=0.85 if k < 9 else 0.10,
        )
        for k in range(10)
    ]
    ranked_372, diag_372 = s3.score_and_rank_candidates_core(
        pool_372, autos, core_v22_hardened=True
    )
    assert diag_372["core_v22_hardened"] is True
    # Legacy replay values on frac_*_agree_15A remain unchanged (additive telemetry only)
    ranked_372_leg, _ = s3.score_and_rank_candidates_core(
        [dict(c) for c in pool_372], autos, core_v22_hardened=False
    )
    leg_by_tag = {c["pose_tag"]: c for c in ranked_372_leg}
    for c in ranked_372:
        assert c["frac_prot_agree_15A"] == leg_by_tag[c["pose_tag"]]["frac_prot_agree_15A"]
        assert c["frac_of3_agree_15A"] == leg_by_tag[c["pose_tag"]]["frac_of3_agree_15A"]

    outlier_rank, outlier_cand = next(
        (idx, c) for idx, c in enumerate(ranked_372) if c["pose_tag"].endswith("seed_204__sample_2")
    )
    assert outlier_rank == 19
    assert outlier_cand["core_excl_150"] >= 0.40  # proves sigma=1.50 A fails to catch #372!
    assert outlier_cand["core_excl_085"] < 0.15
    assert outlier_cand["n_excl_distinct_seeds_125A"] == 0
    assert s3._passes_chow_fallback_floor(outlier_cand, outlier_rank) is False

    # (b) OF3 same-seed twin pair (d=0.30 A from each other, 1.89 A from 18-pose cluster)
    pool_twin = [
        _make_synthetic_candidate("protenix", f"t__seed_{100 + k}__sample_0", origin)
        for k in range(10)
    ] + [
        _make_synthetic_candidate(
            "openfold3",
            f"t__seed_{200 + (k // 2)}__sample_{(k % 2) + 1}",
            origin if k < 8 else (shift_189 if k == 8 else shift_189_twin),
            cal_conf=0.85 if k < 8 else 0.10,
        )
        for k in range(10)
    ]
    ranked_twin, _ = s3.score_and_rank_candidates_core(pool_twin, autos, core_v22_hardened=True)
    twin_rank, twin_cand = next(
        (idx, c)
        for idx, c in enumerate(ranked_twin)
        if c["pose_tag"].endswith("seed_204__sample_1")
    )
    assert twin_rank > 0
    assert twin_cand["n_excl_125A"] == 1  # its same-seed twin is within 0.30 A
    assert twin_cand["n_excl_distinct_seeds_125A"] == 0  # 0 distinct OTHER seeds!
    assert twin_cand["core_excl_085"] < 0.25
    assert s3._passes_chow_fallback_floor(twin_cand, twin_rank) is False

    # (c) 341-like r_idx == 0 low-support hit is NEVER abstained at rank 0
    assert s3._passes_chow_fallback_floor(outlier_cand, rank_idx=0) is True

    # (d) Valid multi-seed secondary cluster at r_idx > 0 (8 poses across >=5 distinct seeds) passes
    shift_sec = origin + np.array([3.50, 0.0, 0.0], dtype=np.float64)
    pool_sec = [
        _make_synthetic_candidate(
            "protenix",
            f"t__seed_{100 + k}__sample_0",
            origin if k < 6 else shift_sec + np.array([0.05 * (k - 6), 0.0, 0.0]),
            cal_conf=0.90 if k < 6 else 0.60,
        )
        for k in range(10)
    ] + [
        _make_synthetic_candidate(
            "openfold3",
            f"t__seed_{200 + (k // 2)}__sample_{(k % 2) + 1}",
            origin if k < 6 else shift_sec + np.array([0.05 * (k - 6), 0.0, 0.0]),
            cal_conf=0.90 if k < 6 else 0.60,
        )
        for k in range(10)
    ]
    ranked_sec, _ = s3.score_and_rank_candidates_core(pool_sec, autos, core_v22_hardened=True)
    sec_rank, sec_cand = next(
        (idx, c) for idx, c in enumerate(ranked_sec) if c["pose_tag"].endswith("seed_106__sample_0")
    )
    assert sec_rank > 0
    assert sec_cand["n_excl_distinct_seeds_125A"] >= 5
    assert sec_cand["core_excl_085"] >= 0.30
    assert s3._passes_chow_fallback_floor(sec_cand, sec_rank) is True


# ---------------------------------------------------------------------------
# Report #4 Spec 4 — Smooth eps_cross Cliff Elimination & MSCS std Floor >= 0.50
# ---------------------------------------------------------------------------


def test_core_v22_smooth_eps_cross_and_mscs_std_floor() -> None:
    """Report #4: Opt-in eps_cross removes -0.4038 cliff; mscs std floor >= 0.50 kills jitter."""
    autos = np.array([[0, 1, 2]], dtype=np.int64)
    # Build 10 tight Protenix poses with exact 0.35 A spacing from pose 0 (regular simplex-like)
    origin = np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [0.0, 1.5, 0.0]], dtype=np.float64)
    rng = np.random.default_rng(7)
    prot_10 = [
        _make_synthetic_candidate(
            "protenix",
            f"t__seed_{100 + k}__sample_0",
            origin if k == 0 else origin + np.array([0.35, 0.0, 0.0]),
            cal_conf=0.90,
            mscs=10.0,
            sucos=0.0,
            ifp=0.0,
        )
        for k in range(10)
    ]
    stray_of3 = _make_synthetic_candidate(
        "openfold3",
        "t__seed_900__sample_1",
        origin + np.array([3.50, 0.0, 0.0]),
        cal_conf=0.00,
        mscs=10.0,
        sucos=0.0,
        ifp=0.0,
    )
    # Include filtered-out OF3 poses (in_s1=False) so n_of3_total == 10 in both 10-vs-0 and 10-vs-1
    ejected_of3 = [
        {
            **_make_synthetic_candidate(
                "openfold3",
                f"t__seed_{901 + k}__sample_1",
                origin + np.array([8.0, 0.0, 0.0]),
                cal_conf=0.0,
            ),
            "in_s1": False,
        }
        for k in range(10)
    ]

    pool_10_0 = [dict(c) for c in prot_10] + [dict(c) for c in ejected_of3]
    pool_10_1 = [dict(c) for c in prot_10] + [dict(stray_of3)] + [dict(c) for c in ejected_of3[:9]]

    # Legacy mode: severe ~ -0.40 cliff between 10-vs-0 and 10-vs-1
    r_leg_0, _ = s3.score_and_rank_candidates_core(pool_10_0, autos, core_v22_hardened=False)
    r_leg_1, _ = s3.score_and_rank_candidates_core(pool_10_1, autos, core_v22_hardened=False)
    top_leg_0 = next(c for c in r_leg_0 if c["pose_tag"] == "t__seed_100__sample_0")
    top_leg_1 = next(c for c in r_leg_1 if c["pose_tag"] == "t__seed_100__sample_0")
    delta_leg = float(top_leg_1["consensus_score"]) - float(top_leg_0["consensus_score"])
    assert delta_leg < -0.35, f"Expected legacy cliff ~ -0.40, got {delta_leg:.4f}"

    # Hardened mode: smooth eps_cross eliminates discontinuity (|delta| < 0.08, monotonic cross_eng)
    r_h_0, _ = s3.score_and_rank_candidates_core(
        [dict(c) for c in pool_10_0], autos, core_v22_hardened=True
    )
    r_h_1, _ = s3.score_and_rank_candidates_core(
        [dict(c) for c in pool_10_1], autos, core_v22_hardened=True
    )
    top_h_0 = next(c for c in r_h_0 if c["pose_tag"] == "t__seed_100__sample_0")
    top_h_1 = next(c for c in r_h_1 if c["pose_tag"] == "t__seed_100__sample_0")
    delta_h = float(top_h_1["consensus_score"]) - float(top_h_0["consensus_score"])
    assert abs(delta_h) < 0.08, f"Expected smooth |delta| < 0.08, got {delta_h:.4f}"
    assert float(top_h_1["cross_engine_score"]) >= float(top_h_0["cross_engine_score"])

    # MSCS 0.0004 raw jitter: 0.1648 swing in legacy vs < 0.001 with std floor >= 0.50
    _ = rng  # deterministic construction
    mscs_grid = np.linspace(10.0000, 10.0004, 20)
    pool_mscs = [
        _make_synthetic_candidate(
            "protenix",
            f"t__seed_{100 + k}__sample_0",
            origin,
            cal_conf=0.80,
            mscs=float(mscs_grid[k]),
        )
        for k in range(20)
    ]
    r_m_leg, _ = s3.score_and_rank_candidates_core(
        [dict(c) for c in pool_mscs], autos, core_v22_hardened=False
    )
    r_m_hard, _ = s3.score_and_rank_candidates_core(
        [dict(c) for c in pool_mscs], autos, core_v22_hardened=True
    )
    swing_leg = max(c["consensus_score"] for c in r_m_leg) - min(
        c["consensus_score"] for c in r_m_leg
    )
    swing_hard = max(c["consensus_score"] for c in r_m_hard) - min(
        c["consensus_score"] for c in r_m_hard
    )
    assert swing_leg == pytest.approx(0.1648, abs=1e-3)
    assert swing_hard < 0.001


# ---------------------------------------------------------------------------
# Report #4 Spec 5 — Opt-In --his51-state {hid,hip} & CLI Replay Defaults
# ---------------------------------------------------------------------------


def test_his51_state_optin_hip_assigns_plus1_on_0h_shell_and_preserves_hid_default() -> None:
    """Opt-in --his51-state hip sets +1 HIP on 0-H B:HIS51 while default stays neutral HID."""
    args_def = s3.parse_args([])
    assert args_def.core_v22_hardened is False
    assert args_def.his51_state == "hid"
    args_opt = s3.parse_args(["--core-v22-hardened", "--his51-state", "hip"])
    assert args_opt.core_v22_hardened is True
    assert args_opt.his51_state == "hip"

    # Extract a 0-H co-fold-like B:HIS51 shell directly from 7H1T.pdb
    st = gemmi.read_structure(str(REC_7H1T))
    his51 = next(r for r in st[0]["B"] if r.seqid.num == 51).clone()
    sub = gemmi.Structure()
    mod = gemmi.Model(1)
    ch = gemmi.Chain("B")
    ch.add_residue(his51)
    mod.add_chain(ch)
    sub.add_model(mod)
    sub.remove_hydrogens()
    pdb_0h = sub.make_pdb_string()

    def _inspect_his51(mol: Chem.Mol) -> tuple[int, int, int, bool]:
        charge_sum = 0
        nd1_hs = 0
        ne2_hs = 0
        for atom in mol.GetAtoms():
            info = atom.GetPDBResidueInfo()
            if info is None:
                continue
            if info.GetChainId().strip() == "B" and info.GetResidueNumber() == 51:
                charge_sum += int(atom.GetFormalCharge())
                aname = info.GetName().strip().upper()
                if aname == "ND1":
                    nd1_hs = sum(1 for nb in atom.GetNeighbors() if nb.GetAtomicNum() == 1)
                elif aname == "NE2":
                    ne2_hs = sum(1 for nb in atom.GetNeighbors() if nb.GetAtomicNum() == 1)
        mmff_ok = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94s") is not None
        return charge_sum, nd1_hs, ne2_hs, mmff_ok

    mol_hid = s3._prepare_ph48_soak_shell_mol(pdb_0h, his51_state="hid")
    mol_hip = s3._prepare_ph48_soak_shell_mol(pdb_0h, his51_state="hip")
    assert _inspect_his51(mol_hid) == (0, 1, 0, True)
    assert _inspect_his51(mol_hip) == (1, 1, 1, True)

    with pytest.raises(ValueError, match="Invalid his51_state"):
        s3._prepare_ph48_soak_shell_mol(pdb_0h, his51_state="invalid_state")
