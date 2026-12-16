# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Regression & immutability documentation test for build_benchmark_splits.py tautomer FP masking.

Verifies that:
  1. ``scripts/build_benchmark_splits.py`` retains both raw SDF template fingerprints
     (``"fp_raw": morgan_gen.GetFingerprint(mol)``) and tautomer-canonicalized ``feats["fp"]``,
     combining them symmetrically via ``tan = max(tan_canon, tan_raw)`` during leakage masking.
  2. The exact 8 ``ZIKV-Bench-142`` self-tautomer entries whose raw-vs-canonical Tanimoto drops
     below ``0.85`` and the exact 8 cross-target pairs that cross ``tan >= 0.50`` are
     deterministically documented.
  3. Frozen ``data/benchmark_142/benchmark_splits.json`` is NEVER mutated by this audit
     and preserves ``zero_leakage_self_audit_passed == True``.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import polars as pl
import pytest
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize

REPO_ROOT = Path(__file__).resolve().parents[1]
BUILD_SPLITS_PY = REPO_ROOT / "scripts" / "build_benchmark_splits.py"
CATALOG_JSON = REPO_ROOT / "data" / "holo_library" / "s1_holo_catalog.json"
TARGETS_CSV = REPO_ROOT / "data" / "benchmark_142" / "targets.csv"
SPLITS_JSON = REPO_ROOT / "data" / "benchmark_142" / "benchmark_splits.json"

# Exact 8 ZIKV-Bench-142 targets whose raw SDF fingerprint vs tautomer-canonicalized query
# fingerprint falls below 0.85 (all 8 remain masked in Crystal-LOO via same_pdb_id & same_ik14).
EXPECTED_8_SELF_TAUTOMER_LT_085: frozenset[str] = frozenset(
    {
        "7H1Q_A1AJO",
        "7H25_K4R",
        "7HPD_A1BGV",
        "7HPE_A1BGU",
        "7HPF_A1BG9",
        "7IAC_A1B8R",
        "7IAD_A1B9I",
        "7ZLC_IXU",
    }
)

# Exact 8 cross-target (query, template) pairs crossing the Series-LOO tan >= 0.50 boundary
# when template fingerprints are tautomer-canonicalized (raw < 0.50 <= canonical).
EXPECTED_8_CROSS_TAUTOMER_PAIRS_GE_050: frozenset[tuple[str, str]] = frozenset(
    {
        ("7I9X_A1B8Q", "7IAC_A1B8R"),
        ("7I9X_A1B8Q", "7IAD_A1B9I"),
        ("7IA1_A1B8K", "7IAD_A1B9I"),
        ("7IA4_A1B8H", "7IAD_A1B9I"),
        ("7IAC_A1B8R", "7IAD_A1B9I"),
        ("7IAD_A1B9I", "7IAC_A1B8R"),
        ("7ZLC_IXU", "5H6V_7HS"),
        ("7ZLC_IXU", "5YOF_7HS"),
    }
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.skipif(
    not (REPO_ROOT / "data/holo_library/aligned_s1_ligands").exists(),
    reason="Requires Stage 03 holo library build",
)
def test_build_splits_v2_line205_tautomer_fingerprint_asymmetry_and_immutability() -> None:
    """Document the exact 8 tautomer pairs at build_benchmark_splits.py:205 without mutation."""
    splits_sha_before = _sha256(SPLITS_JSON)

    # 1. Confirm scripts/build_benchmark_splits.py uses symmetric max(tan_canon, tan_raw) masking
    #    (closing the raw-vs-tautomer asymmetry while keeping benchmark_splits.json intact)
    src_text = BUILD_SPLITS_PY.read_text(encoding="utf-8")
    assert "tan = max(tan_canon, tan_raw)" in src_text, (
        "Expected symmetric raw+canonical Tanimoto union in scripts/build_benchmark_splits.py"
    )
    assert '"fp_raw": morgan_gen.GetFingerprint(mol)' in src_text, (
        "Expected explicit raw template fingerprint retention in scripts/build_benchmark_splits.py"
    )

    # 2. Recompute raw-SDF vs tautomer-canonicalized Morgan-2 fingerprints across S1 catalog
    cat = json.loads(CATALOG_JSON.read_text(encoding="utf-8"))
    tdf = pl.read_csv(TARGETS_CSV)
    mgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    te = rdMolStandardize.TautomerEnumerator()

    tmpls: list[tuple[str, object, object]] = []
    for entry in cat["entries"]:
        sdf_mol = Chem.SDMolSupplier(
            str(REPO_ROOT / entry["sdf_path"]), removeHs=True, sanitize=True
        )[0]
        assert sdf_mol is not None
        mol_raw = Chem.RemoveAllHs(sdf_mol)
        sm_mol = Chem.RemoveAllHs(Chem.MolFromSmiles(str(entry["canonical_smiles"])))
        mol_canon = Chem.RemoveAllHs(te.Canonicalize(sm_mol))
        tmpls.append(
            (
                str(entry["entry_id"]),
                mgen.GetFingerprint(mol_raw),
                mgen.GetFingerprint(mol_canon),
            )
        )

    self_lt_085: set[str] = set()
    cross_ge_050_gained: set[tuple[str, str]] = set()
    for row in tdf.iter_rows(named=True):
        qid = str(row["target_id"])
        qmol = Chem.RemoveAllHs(Chem.MolFromSmiles(str(row["smiles"])))
        qfp = mgen.GetFingerprint(Chem.RemoveAllHs(te.Canonicalize(qmol)))
        for tid, fp_raw, fp_canon in tmpls:
            t_raw = float(DataStructs.TanimotoSimilarity(qfp, fp_raw))
            t_can = float(DataStructs.TanimotoSimilarity(qfp, fp_canon))
            if qid == tid and t_raw < 0.85 <= t_can:
                self_lt_085.add(qid)
            elif qid != tid and t_raw < 0.50 <= t_can:
                cross_ge_050_gained.add((qid, tid))

    assert self_lt_085 == EXPECTED_8_SELF_TAUTOMER_LT_085
    assert cross_ge_050_gained == EXPECTED_8_CROSS_TAUTOMER_PAIRS_GE_050

    # 3. Verify frozen benchmark_splits.json integrity and self-audit without mutating it
    splits = json.loads(SPLITS_JSON.read_text(encoding="utf-8"))
    assert splits["zero_leakage_self_audit_passed"] is True
    for qid in EXPECTED_8_SELF_TAUTOMER_LT_085:
        assert qid in splits["crystal_loo_forbidden_s1"][qid]
    assert _sha256(SPLITS_JSON) == splits_sha_before
