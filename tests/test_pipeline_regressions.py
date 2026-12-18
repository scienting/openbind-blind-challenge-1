# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Cross-stage pipeline data, lineage, and runtime regression guards (Stages 01-10).

Protects against every major pipeline regression encountered during OpenBind BC1:
  1. Stage 01/03 parity: canonical 7H2O reference PDB matches ``receptors_154/7H2O.pdb``
     byte-for-byte (1,476 heavy atoms, chains A/B, 0 H).
  2. Stage 04/05 cryptographic lineage: ``protomer_pairs_175.json``,
     ``ring_nh_tautomers_blind400.json``, and ``ligand_prep_audit.json`` all match
     ``ligand_prep_telemetry.csv`` SHA-256 (``58b8be02ce93...``).
  3. Stage 03/04/05 selective receptor, soak-shell, split, and OST parity coverage
     (including exact ``B:HIS51`` 17-atom HID, ``B:HIS47`` 18-atom HIP, and 5 Chain W waters).
  4. Stage 07/08/09 release, receptor ban (4 PanDDA + 6 torn ``G_1002322``), and
     ``MODEL_PROVENANCE.json`` single-atom H link cap wording invariants.
  5. Guard 1: ``select_and_assemble.py`` fails closed with ``FileNotFoundError`` when
     ``ALIGNED_LIG_DIR`` is missing or empty (no silent ``SuCOS = 0.0``).
  6. Guard 2: ``build_benchmark_splits.py`` + ``build_compatibility_matrix.py`` symmetric
     raw+tautomer Series-LOO masking covers all 5 formerly leaked pairs and all 8
     cross-tautomer pairs with 0 Crystal-LOO / Series-LOO leakage.
  7. Guard 3: ``prepare_protomers.py`` ``[nH+;r5,r6]`` deprotonation handles both 5- and
     6-membered aromatic cations, and full Blind-400 protomer/tautomer rebuild reproduces
     all 175/175 pairs and 82+3 ring-NH tautomers cleanly.
  8. Guard 4: ``build_fragment_merges.py --skip-bench`` never opens ``benchmark_splits.json``
     or ``baseline_cedar_equiv_v2.json`` (verified by AST and runtime monkeypatch).
  9. Guard 5: ``config/workflow.yaml``, all 10 ``workflow/rules/*.smk`` script paths,
     ``mode=full_gpu`` DAG dry-run (38 jobs), and isolated git-tracked-only ``mode=replay``
     DAG dry-run (12 jobs with stub release assets).
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import re
import shutil
import subprocess
import sys
import types
import zipfile
from pathlib import Path
from typing import Any

import gemmi
import pandas as pd
import polars as pl
import pytest
import yaml
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import build_benchmark_splits as bbs  # noqa: E402
import build_compatibility_matrix as bcm  # noqa: E402
import build_fragment_merges as bfm  # noqa: E402
import select_and_assemble as s3  # noqa: E402

BANNED_PANDDA_RECEPTORS: frozenset[str] = frozenset({"7IAD", "7H22", "7I9Q", "7I9O"})
TORN_G1002322_RECEPTORS: frozenset[str] = frozenset(
    {"7HOT", "7HOP", "7HP4", "7HOU", "7HOW", "7HP6"}
)
EXPECTED_5_MEDOIDS: frozenset[str] = frozenset({"7H1T", "7H26", "7H2O", "7IA8", "7ZLC"})
EXPECTED_7_SOAK_RECEPTORS: frozenset[str] = frozenset(
    {"7H1T", "7H26", "7H28", "7H2O", "7I9N", "7IA8", "7ZLC"}
)
EXPECTED_10_RECEPTORS_154: frozenset[str] = EXPECTED_7_SOAK_RECEPTORS | frozenset(
    {"7H1J", "7H2R", "7HOL"}
)

FORMERLY_LEAKED_5_RAW_PAIRS: tuple[tuple[str, str], ...] = (
    ("7HPF_A1BG9", "7HPC_A1BGW"),
    ("7IAC_A1B8R", "7IA8_A1B8V"),
    ("7IAD_A1B9I", "7IAE_A1B9J"),
    ("7ZLC_IXU", "7ZLD_IY3"),
    ("7ZLC_IXU", "7ZMI_IXJ"),
)
CROSS_TAUTOMER_8_CANON_PAIRS: tuple[tuple[str, str], ...] = (
    ("7I9X_A1B8Q", "7IAC_A1B8R"),
    ("7I9X_A1B8Q", "7IAD_A1B9I"),
    ("7IA1_A1B8K", "7IAD_A1B9I"),
    ("7IA4_A1B8H", "7IAD_A1B9I"),
    ("7IAC_A1B8R", "7IAD_A1B9I"),
    ("7IAD_A1B9I", "7IAC_A1B8R"),
    ("7ZLC_IXU", "5H6V_7HS"),
    ("7ZLC_IXU", "5YOF_7HS"),
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _find_snakemake() -> str:
    candidate = Path(sys.executable).parent / "snakemake"
    if candidate.is_file():
        return str(candidate)
    resolved = shutil.which("snakemake")
    assert resolved is not None, "snakemake executable not found in current environment"
    return resolved


def _load_prepare_protomers() -> types.ModuleType:
    """Load scripts/prepare_protomers.py cleanly even when OpenMM is absent in dev env."""
    stubbed: list[str] = []
    if importlib.util.find_spec("openmm") is None:
        for mod_name in ("openmm", "openmm.app", "openmm.unit"):
            if mod_name not in sys.modules:
                sys.modules[mod_name] = types.ModuleType(mod_name)
                stubbed.append(mod_name)
    try:
        spec = importlib.util.spec_from_file_location(
            "prepare_protomers_regression_mod", SCRIPTS_DIR / "prepare_protomers.py"
        )
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        for mod_name in stubbed:
            sys.modules.pop(mod_name, None)


def test_stage01_stage03_canonical_7h2o_byte_parity() -> None:
    """Stage 01/03: ref_7h2o_canonical.pdb is byte-identical to receptors_154/7H2O.pdb."""
    ref_pdb = REPO_ROOT / "data/holo_library/ref_7h2o_canonical.pdb"
    rec_pdb = REPO_ROOT / "data/holo_library/receptors_154/7H2O.pdb"
    assert ref_pdb.is_file() and rec_pdb.is_file()
    assert ref_pdb.read_bytes() == rec_pdb.read_bytes()
    assert _sha256_file(ref_pdb) == _sha256_file(rec_pdb)

    st = gemmi.read_structure(str(ref_pdb))
    model = st[0]
    chains = [c.name for c in model]
    assert chains == ["A", "B"]
    assert len(model["A"]) == 39
    assert len(model["B"]) == 156
    atoms = [a for c in model for r in c for a in r]
    assert len(atoms) == 1476
    assert sum(1 for a in atoms if a.element.is_hydrogen) == 0


def test_stage04_stage05_ligand_prep_cryptographic_lineage() -> None:
    """Stage 04/05: protomer, tautomer, and audit JSONs match ligand_prep_telemetry.csv SHA-256."""
    tel_csv = REPO_ROOT / "data/triage/ligand_prep_telemetry.csv"
    tel_sha = _sha256_file(tel_csv)
    assert tel_sha.startswith("58b8be02ce93"), f"Unexpected telemetry SHA-256: {tel_sha}"

    prot = json.loads(
        (REPO_ROOT / "data/triage/protomer_pairs_175.json").read_text(encoding="utf-8")
    )
    assert prot["source_csv"] == "data/triage/ligand_prep_telemetry.csv"
    assert prot["source_csv_sha256"] == tel_sha
    assert prot["n_targets"] == len(prot["protomer_pairs"]) == 175
    assert prot["stratum_counts"] == {
        "acid_neutral_pair_(-1,0)": 5,
        "zwitterion_cation_pair_(0_zwit,+1)": 5,
        "monobase_pair_(0,+1)": 50,
        "polybase_pair_(+1,+2)_or_(+2,+3)": 115,
    }

    taut = json.loads(
        (REPO_ROOT / "data/triage/ring_nh_tautomers_blind400.json").read_text(encoding="utf-8")
    )
    assert taut["source_csv"] == "data/triage/ligand_prep_telemetry.csv"
    assert taut["source_csv_sha256"] == tel_sha
    assert taut["n_blind400_scanned"] == 400
    assert taut["n_ph48_asymmetric_targets"] == 82
    assert taut["n_deprot_state_asymmetric_targets"] == 3

    audit = json.loads(
        (REPO_ROOT / "data/triage/ligand_prep_audit.json").read_text(encoding="utf-8")
    )
    assert audit["artifacts"]["ligand_telemetry_csv_sha256"] == tel_sha


def test_stage03_stage05_selective_receptors_soak_shells_and_splits_coverage() -> None:
    """Stage 03-05: selective receptor panels, soak-shell atom counts, splits, and OST JSONs."""
    rec5 = {p.stem for p in (REPO_ROOT / "data/holo_library/receptors").glob("*.pdb")}
    assert rec5 == EXPECTED_5_MEDOIDS

    rec10_paths = sorted((REPO_ROOT / "data/holo_library/receptors_154").glob("*.pdb"))
    assert {p.stem for p in rec10_paths} == EXPECTED_10_RECEPTORS_154
    for p in rec10_paths:
        st = gemmi.read_structure(str(p))
        atoms = [a for c in st[0] for r in c for a in r]
        assert len(atoms) == 1476, f"{p.name}: expected 1,476 heavy atoms, got {len(atoms)}"
        assert sum(1 for a in atoms if a.element.is_hydrogen) == 0

    soak_paths = sorted((REPO_ROOT / "data/holo_library/receptors_soak_ph48").glob("*.pdb"))
    assert {p.stem for p in soak_paths} == EXPECTED_7_SOAK_RECEPTORS
    for p in soak_paths:
        st = gemmi.read_structure(str(p))
        model = st[0]
        his47 = next(r for r in model["B"] if r.seqid.num == 47)
        his51 = next(r for r in model["B"] if r.seqid.num == 51)
        assert len(his47) == 18, f"{p.name}: expected B:HIS47 HIP (18 atoms), got {len(his47)}"
        assert len(his51) == 17, f"{p.name}: expected B:HIS51 HID (17 atoms), got {len(his51)}"
        waters = list(model["W"])
        assert len(waters) == 5, f"{p.name}: expected 5 Chain W Tier-1 waters, got {len(waters)}"
        assert all(len(w) == 3 for w in waters), f"{p.name}: every Tier-1 water must have 3 atoms"

    splits = json.loads(
        (REPO_ROOT / "data/benchmark_142/benchmark_splits.json").read_text(encoding="utf-8")
    )
    assert splits["n_targets"] == 142
    assert splits["zero_leakage_self_audit_passed"] is True
    assert len(splits["crystal_loo_forbidden_s1"]) == 142
    assert len(splits["series_loo_forbidden_s1"]) == 142

    triage = pl.read_csv(REPO_ROOT / "data/triage/blind400_triage.csv")
    expected_ids = {f"blind_challenge_{i:03d}" for i in range(1, 401)}
    assert set(triage["molecule_name"].to_list()) == expected_ids

    ost_jsons = sorted((REPO_ROOT / "data/benchmark_142/ost_parity").glob("*_ost.json"))
    assert len(ost_jsons) == 10
    for oj in ost_jsons:
        assert oj.stat().st_size > 0
        payload = json.loads(oj.read_text(encoding="utf-8"))
        assert isinstance(payload, dict) and payload


def test_stage07_stage09_release_provenance_and_receptor_ban_invariants() -> None:
    """Stage 07-09: submission telemetry targets/bans, MODEL_PROVENANCE H-caps, Batch-0 & A5."""
    triage = pl.read_csv(REPO_ROOT / "data/triage/blind400_triage.csv")
    expected_targets = set(triage["molecule_name"].to_list())

    sub = json.loads(
        (REPO_ROOT / "results/releases/submission.telemetry.json").read_text(encoding="utf-8")
    )
    per_target = sub["per_target"]
    assert len(per_target) == 400
    sub_targets = {str(r["target_id"]) for r in per_target}
    assert sub_targets == expected_targets

    forbidden_recs = BANNED_PANDDA_RECEPTORS | TORN_G1002322_RECEPTORS
    for rec in per_target:
        raw_rec_id = str(rec["receptor_id"]).upper()
        base_pdb = raw_rec_id.removeprefix("TRACK1_")
        assert base_pdb not in forbidden_recs, (
            f"Forbidden receptor {raw_rec_id} found for {rec['target_id']}"
        )

    audit = sub["final_zip_audit"]
    assert audit["all_pass"] is True
    assert audit["n_pb27_pass"] == 400
    assert audit["n_stereo_pass"] == 400
    assert audit["gates_n_errors"] == 0
    assert sub["mdanalysis_isolated_audit"]["official_ok"] is True
    assert sub["mdanalysis_isolated_audit"]["official_val_errors"] == 0
    assert sub["zero_banned_receptors"] is True
    assert sub["zero_cofold_peptide_gt_015A"] is True
    assert sub["zero_symwall_lt_235A"] is True

    prov = json.loads(
        (REPO_ROOT / "results/audit/MODEL_PROVENANCE.json").read_text(encoding="utf-8")
    )
    assert prov["schema_version"] == "2.0.0"
    skew_note = str(prov["locked_122_track1_trunk_lineage"]["historical_crcd_commit_skew"])
    assert "single-atom H link" in skew_note
    assert "1.01 A N-H, 1.09 A C-H" in skew_note
    assert "not Track-1 cutouts" in skew_note

    batch0 = json.loads(
        (REPO_ROOT / "results/poses/batch0_cofold_validation.json").read_text(encoding="utf-8")
    )
    assert len(batch0["per_target"]) == 5
    assert batch0["gates"]["all_gates_pass"] is True

    a5 = json.loads(
        (REPO_ROOT / "results/poses/a5_merges_blind400/a5_merges_blind400_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    assert a5["summary"]["n_flagged"] == 114
    assert a5["summary"]["n_all_hygiene_pass"] == 81
    assert a5["summary"]["n_banned_receptors_used"] == 0
    emitted_sdfs = [e["sdf_path"] for e in a5["entries"] if e.get("sdf_path")]
    assert len(emitted_sdfs) == 81
    assert all((REPO_ROOT / rel).is_file() for rel in emitted_sdfs)


def test_guard1_select_and_assemble_fails_closed_on_missing_or_empty_aligned_lig_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Guard 1: select_and_assemble raises FileNotFoundError before scoring if SDF dir is empty."""
    stub_zip = tmp_path / "stub_track1.zip"
    with zipfile.ZipFile(stub_zip, "w") as zf:
        for idx in range(1, 401):
            zf.writestr(f"blind_challenge_{idx:03d}.pdb", "END\n")

    def _forbidden_worker_payload() -> dict[str, Any]:
        raise AssertionError("_build_shared_worker_payload must not run when ALIGNED_LIG_DIR empty")

    monkeypatch.setattr(s3, "_build_shared_worker_payload", _forbidden_worker_payload)

    missing_dir = tmp_path / "does_not_exist_aligned_s1_ligands"
    empty_dir = tmp_path / "empty_aligned_s1_ligands"
    empty_dir.mkdir()

    for bad_dir in (missing_dir, empty_dir):
        monkeypatch.setattr(s3, "ALIGNED_LIG_DIR", bad_dir)
        with pytest.raises(FileNotFoundError, match="aligned S1 holo ligands"):
            s3.run_blind400_assembly(
                out_zip=tmp_path / "out.zip",
                cofold_inputs=[],
                track1_zip=stub_zip,
                a5_manifest=None,
                starting_map_csv=REPO_ROOT / "data/triage/blind400_starting_structure_map.csv",
                blinded_csv=REPO_ROOT / "data/triage/openbind-blind-challenge-1-TEST-BLINDED.csv",
                locked_policy="verbatim_track1",
                workers=1,
                telemetry_json=tmp_path / "out.telemetry.json",
            )

    # Also assert run_validate_batch0 fails closed on empty ALIGNED_LIG_DIR before worker setup.
    fake_cofold = {t["target_id"]: [{"stub": i} for i in range(4)] for t in s3.BATCH0_P4322_TARGETS}
    monkeypatch.setattr(s3, "discover_cofold_inputs", lambda *_args, **_kwargs: fake_cofold)
    monkeypatch.setattr(s3, "ALIGNED_LIG_DIR", empty_dir)
    with pytest.raises(FileNotFoundError, match="aligned S1 holo ligands"):
        s3.run_validate_batch0(
            raw_dir=tmp_path,
            out_json=tmp_path / "batch0.json",
            workers=1,
        )


def test_guard2_series_loo_symmetric_raw_and_tautomer_masking_zero_leakage() -> None:
    """Guard 2: raw+tautomer Morgan-2/Murcko union masks all 5 raw + 8 cross-tautomer pairs."""
    mgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    cat = json.loads(
        (REPO_ROOT / "data/holo_library/s1_holo_catalog.json").read_text(encoding="utf-8")
    )
    cat_by_id = {str(e["entry_id"]): e for e in cat["entries"]}
    tdf = pd.read_csv(REPO_ROOT / "data/benchmark_142/targets.csv")
    tdf_idx = tdf.set_index("target_id")

    def _pair_tanimotos(qid: str, tid: str) -> tuple[float, float, float]:
        qf = bbs._compute_mol_features(str(tdf_idx.loc[qid, "smiles"]), mgen)
        assert {"fp", "fp_raw", "murcko", "murcko_raw"}.issubset(qf)
        entry = cat_by_id[tid]
        sdf_mol = Chem.RemoveAllHs(
            Chem.SDMolSupplier(str(REPO_ROOT / entry["sdf_path"]), removeHs=True, sanitize=True)[0]
        )
        tf = bbs._compute_mol_features(str(entry["canonical_smiles"]), mgen)
        tf_fp_raw = mgen.GetFingerprint(sdf_mol)
        tan_canon = float(DataStructs.TanimotoSimilarity(qf["fp"], tf["fp"]))
        tan_raw = float(DataStructs.TanimotoSimilarity(qf["fp_raw"], tf_fp_raw))
        tan_asym = float(DataStructs.TanimotoSimilarity(qf["fp"], tf_fp_raw))
        return tan_canon, tan_raw, tan_asym

    # All 5 formerly leaked pairs have tan_canon < 0.50 <= tan_raw -> masked by symmetric union.
    for qid, tid in FORMERLY_LEAKED_5_RAW_PAIRS:
        tan_canon, tan_raw, _ = _pair_tanimotos(qid, tid)
        assert tan_canon < 0.50 <= tan_raw, (
            f"Expected raw-only mask boundary for {qid}/{tid}: canon={tan_canon}, raw={tan_raw}"
        )
        assert max(tan_canon, tan_raw) >= 0.50

    # All 8 cross-tautomer pairs had historical asymmetric tan(q_canon, t_raw) < 0.50 <= tan_canon.
    for qid, tid in CROSS_TAUTOMER_8_CANON_PAIRS:
        tan_canon, tan_raw, tan_asym = _pair_tanimotos(qid, tid)
        assert tan_asym < 0.50 <= tan_canon, (
            f"Expected cross-tautomer mask boundary for {qid}/{tid}: "
            f"asym={tan_asym}, canon={tan_canon}, raw={tan_raw}"
        )
        assert max(tan_canon, tan_raw) >= 0.50

    # Independent cross-check through build_compatibility_matrix.build_loo_masks: 0 leakage!
    templates = []
    for entry in cat["entries"]:
        mol = Chem.RemoveAllHs(
            Chem.SDMolSupplier(str(REPO_ROOT / entry["sdf_path"]), removeHs=True, sanitize=True)[0]
        )
        templates.append(
            {
                "entry_id": str(entry["entry_id"]),
                "pdb_id": str(entry["pdb_id"]).upper(),
                "ik14": Chem.MolToInchiKey(mol)[:14],
                "murcko": MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False),
                "mol_bytes": mol.ToBinary(),
            }
        )
    masks, audit = bcm.build_loo_masks(
        tdf, templates, REPO_ROOT / "data/benchmark_142/benchmark_splits.json"
    )
    assert audit["used_splits_v2_keys"] is True
    assert audit["crystal_loo_leaks"] == 0
    assert audit["series_loo_leaks"] == 0
    for qid, tid in FORMERLY_LEAKED_5_RAW_PAIRS:
        assert tid in masks["series_loo"][qid], f"{tid} leaked in series_loo for {qid}"


def test_guard3_prepare_protomers_arom_nh_plus_and_full_blind400_build() -> None:
    """Guard 3: [nH+;r5,r6] handles 5- and 6-membered cations; full Blind-400 yields 175/175."""
    pp = _load_prepare_protomers()
    assert "openmm" not in sys.modules or importlib.util.find_spec("openmm") is not None

    # 5-membered benzimidazolium, 5-membered imidazolium, and 6-membered aminopyridinium
    cation_cases = [
        ("c1ccc2[nH]c[nH+]c2c1", 0),
        ("Cc1c[nH+]c[nH]1", 0),
        ("O=C(Cc1c[nH]c2ccccc12)NCc1ccc(N2CCCC2)[nH+]c1", 0),
    ]
    for smi_cation, expected_q in cation_cases:
        mol_in = Chem.MolFromSmiles(smi_cation)
        assert mol_in is not None and Chem.GetFormalCharge(mol_in) == expected_q + 1
        smi_out, q_out, n_idx = pp._deprot_arom_nh_plus(smi_cation)
        assert q_out == expected_q
        assert n_idx >= 0
        mol_out = Chem.MolFromSmiles(smi_out)
        assert mol_out is not None
        assert Chem.GetFormalCharge(mol_out) == expected_q
        assert mol_out.GetNumHeavyAtoms() == mol_in.GetNumHeavyAtoms()

    with pytest.raises(ValueError, match="No aromatic"):
        pp._deprot_arom_nh_plus("c1ccncc1")

    # Full Blind-400 protomer + ring-NH tautomer rebuild reproduces tracked JSONs cleanly.
    df = pd.read_csv(REPO_ROOT / "data/triage/ligand_prep_telemetry.csv")
    df_b400 = df[df["dataset"] == "blind400"].copy()
    assert len(df_b400) == 400

    rebuilt_prot = pp.build_protomer_pairs_175(df_b400)
    rebuilt_taut = pp.build_ring_nh_tautomers_blind400(df_b400, rebuilt_prot)

    assert rebuilt_prot["n_targets"] == len(rebuilt_prot["protomer_pairs"]) == 175
    assert rebuilt_taut["n_blind400_scanned"] == 400
    assert rebuilt_taut["n_ph48_asymmetric_targets"] == 82
    assert rebuilt_taut["n_deprot_state_asymmetric_targets"] == 3

    tracked_prot = json.loads(
        (REPO_ROOT / "data/triage/protomer_pairs_175.json").read_text(encoding="utf-8")
    )
    tracked_taut = json.loads(
        (REPO_ROOT / "data/triage/ring_nh_tautomers_blind400.json").read_text(encoding="utf-8")
    )
    assert rebuilt_prot == tracked_prot
    assert rebuilt_taut == tracked_taut


def test_guard4_build_fragment_merges_skip_bench_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Guard 4: build_fragment_merges.py --skip-bench never reads benchmark splits or baseline."""
    src_path = SCRIPTS_DIR / "build_fragment_merges.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    main_fn = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main"
    )

    def _is_not_skip_bench(test_node: ast.expr) -> bool:
        return (
            isinstance(test_node, ast.UnaryOp)
            and isinstance(test_node.op, ast.Not)
            and isinstance(test_node.operand, ast.Attribute)
            and isinstance(test_node.operand.value, ast.Name)
            and test_node.operand.value.id == "args"
            and test_node.operand.attr == "skip_bench"
        )

    bench_consts = {"SPLITS_V2_JSON", "BASELINE_CEDAR_JSON"}
    unguarded_uses: list[str] = []
    guarded_seen: set[str] = set()

    def _walk(node: ast.AST, inside_skip_bench_guard: bool) -> None:
        if isinstance(node, ast.If) and _is_not_skip_bench(node.test):
            for child in node.body:
                _walk(child, True)
            for child in node.orelse:
                _walk(child, inside_skip_bench_guard)
            return
        if isinstance(node, ast.Name) and node.id in bench_consts:
            if inside_skip_bench_guard:
                guarded_seen.add(node.id)
            else:
                unguarded_uses.append(f"{node.id}@L{node.lineno}")
        for child in ast.iter_child_nodes(node):
            _walk(child, inside_skip_bench_guard)

    _walk(main_fn, False)
    assert not unguarded_uses, f"Benchmark JSONs accessed outside --skip-bench: {unguarded_uses}"
    assert guarded_seen == bench_consts

    # Runtime monkeypatch proof: sentinel non-existent paths must never be opened.
    monkeypatch.setattr(bfm, "SPLITS_V2_JSON", tmp_path / "DO_NOT_OPEN_benchmark_splits.json")
    monkeypatch.setattr(
        bfm, "BASELINE_CEDAR_JSON", tmp_path / "DO_NOT_OPEN_baseline_cedar_equiv_v2.json"
    )
    monkeypatch.setattr(
        sys, "argv", ["build_fragment_merges.py", "--skip-bench", "--skip-blind400"]
    )
    bfm.main()


def test_guard5_snakemake_config_scripts_and_dag_dry_runs(tmp_path: Path) -> None:
    """Guard 5: workflow.yaml, rule scripts, mode=full_gpu DAG, and fresh-clone mode=replay DAG."""
    wf_cfg = yaml.safe_load((REPO_ROOT / "config/workflow.yaml").read_text(encoding="utf-8"))
    assert wf_cfg["mode"] in ("replay", "full_gpu")
    assert {"containers", "weights", "threads", "anchors", "opt_in_audits"}.issubset(wf_cfg)

    smk_files = sorted((REPO_ROOT / "workflow/rules").glob("*.smk"))
    assert len(smk_files) == 10
    script_ref_re = re.compile(r"scripts/[A-Za-z0-9_]+\.py")
    referenced_scripts: set[str] = set()
    for smk_file in smk_files:
        text = smk_file.read_text(encoding="utf-8")
        referenced_scripts.update(script_ref_re.findall(text))
    assert len(referenced_scripts) >= 25
    missing_scripts = sorted(s for s in referenced_scripts if not (REPO_ROOT / s).is_file())
    assert not missing_scripts, f"Missing scripts referenced by Snakemake rules: {missing_scripts}"

    snakemake_bin = _find_snakemake()
    tracked_files = subprocess.check_output(
        ["git", "ls-files"], cwd=REPO_ROOT, text=True
    ).splitlines()

    # Build a clean fresh-clone worktree from ONLY git-tracked files in tmp_path so
    # neither dry-run leaves .snakemake/ artifacts in the repo checkout.
    clone_dir = tmp_path / "fresh_clone"
    for rel in tracked_files:
        src = REPO_ROOT / rel
        if not src.exists():
            continue
        dst = clone_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.symlink_to(src)

    # 1. mode=full_gpu DAG dry-run (all 38 jobs cleanly resolved)
    proc_gpu = subprocess.run(
        [
            snakemake_bin,
            "-s",
            str(clone_dir / "workflow/Snakefile"),
            "--directory",
            str(clone_dir),
            "-n",
            "--forceall",
            "--cores",
            "1",
            "--config",
            "mode=full_gpu",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_gpu.returncode == 0, f"full_gpu dry-run failed:\n{proc_gpu.stderr}"
    assert "total" in proc_gpu.stdout and "38" in proc_gpu.stdout

    # 2. mode=replay DAG dry-run with 0-byte stubs for ONLY the 6 external replay cofold tarballs
    # (track1_physics_trunk.zip is already git-tracked and present in clone_dir).
    assert (clone_dir / wf_cfg["anchors"]["track1_physics_zip"]).is_file()
    replay_assets = [
        f"results/cofold_chunks/ob1_stage2_chunk{i:02d}_analysis/"
        f"ob1_stage2_chunk{i:02d}_raw_cofold_outputs.tar.gz"
        for i in range(6)
    ]
    for rel in replay_assets:
        stub = clone_dir / rel
        assert not stub.is_symlink(), f"Refusing to overwrite symlinked tracked file: {rel}"
        stub.parent.mkdir(parents=True, exist_ok=True)
        stub.write_bytes(b"")

    proc_replay = subprocess.run(
        [
            snakemake_bin,
            "-s",
            str(clone_dir / "workflow/Snakefile"),
            "--directory",
            str(clone_dir),
            "-n",
            "--forceall",
            "--cores",
            "1",
            "--config",
            "mode=replay",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_replay.returncode == 0, f"replay dry-run failed:\n{proc_replay.stderr}"
    assert "assemble_base" in proc_replay.stdout
    assert "build_submission" in proc_replay.stdout
    assert "certify_submission_archive" in proc_replay.stdout
    assert "12" in proc_replay.stdout

    # 3. Opt-in Stage-10 rules dry-run cleanly (REV-001 regression guard: no undeclared
    # {input.track1_physics_zip} or unsupported CLI flags on risk-triage rules).
    for extra_target, opt_flag in (
        (
            "results/audit/blind400_prospective_risk_manifest.json",
            "opt_in_audits={enable_prospective_risk_triage: true}",
        ),
        (
            "results/audit/postmortem_summary.json",
            "opt_in_audits={enable_postmortem_analysis: true}",
        ),
    ):
        proc_opt = subprocess.run(
            [
                snakemake_bin,
                "-s",
                str(clone_dir / "workflow/Snakefile"),
                "--directory",
                str(clone_dir),
                "-n",
                "-f",
                "--cores",
                "1",
                extra_target,
                "--config",
                "mode=replay",
                opt_flag,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_opt.returncode == 0, (
            f"Stage-10 opt-in dry-run failed for {extra_target}:\n{proc_opt.stderr}"
        )
