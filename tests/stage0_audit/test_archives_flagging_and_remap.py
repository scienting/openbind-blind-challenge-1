# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""TASK-05 unit tests closing DEF-504 (PB-first F_flag, zero-drift schema remap, SHA-256 checks)."""

from __future__ import annotations

import io
import tarfile
import zipfile
from pathlib import Path

import gemmi
import pytest

from scienting.openbind1.stage0_audit import (
    HardDefectFlags,
    SchemaRemapError,
    Stage0AuditError,
    build_pb_first_flag_set,
    remap_canonical_195aa_metadata,
    sha256_file,
    verify_archive_manifest,
)
from scienting.openbind1.structure_analysis import load_reference_7h2o

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_235A_cc_clash_pb0_captured_in_fflag() -> None:
    """Verify DEF-504: HPD_geom==0 & PB==0 (e.g., 2.35 A C...C clash) enters F_flag_pb0."""
    unlocked = {
        "blind_clean": HardDefectFlags(
            blpr_tyr130=False,
            min_blpr_dist_a=4.5,
            clash_asu=False,
            min_asu_dist_a=3.1,
            clash_sym_bb=False,
            min_sym_bb_dist_a=float("inf"),
            pb_all_pass=True,
        ),
        "blind_235_cc_pb0": HardDefectFlags(
            blpr_tyr130=False,
            min_blpr_dist_a=4.5,
            clash_asu=False,  # 2.35 A >= 2.20 A CLASH_ASU, but fails PoseBusters (< 2.55 A).
            min_asu_dist_a=2.35,
            clash_sym_bb=False,
            min_sym_bb_dist_a=float("inf"),
            pb_all_pass=False,
        ),
        "blind_blpr_only": HardDefectFlags(
            blpr_tyr130=True,
            min_blpr_dist_a=2.70,
            clash_asu=False,
            min_asu_dist_a=3.1,
            clash_sym_bb=False,
            min_sym_bb_dist_a=float("inf"),
            pb_all_pass=True,
        ),
    }
    f_pb0, f_geom, f_all = build_pb_first_flag_set(unlocked)
    assert f_pb0 == frozenset({"blind_235_cc_pb0"})
    assert f_geom == frozenset({"blind_blpr_only"})
    assert f_all == frozenset({"blind_235_cc_pb0", "blind_blpr_only"})

    # Calling before PB evaluation must fail fast (never build incomplete F_flag).
    incomplete = {
        "blind_unscored": HardDefectFlags(
            blpr_tyr130=False,
            min_blpr_dist_a=4.5,
            clash_asu=False,
            min_asu_dist_a=3.1,
            clash_sym_bb=False,
            min_sym_bb_dist_a=float("inf"),
            pb_all_pass=None,
        )
    }
    with pytest.raises(Stage0AuditError, match="PoseBusters"):
        build_pb_first_flag_set(incomplete)


def test_schema_remap_zero_coord_drift() -> None:
    """Verify DEF-410/504: 1-based chains remap to A:50-88/B:16-171 with 0.0 A coord drift."""
    ref_pdb = REPO_ROOT / "data/holo_library/receptors_154/7H2O.pdb"
    ref = load_reference_7h2o(ref_pdb)
    st = gemmi.read_structure(str(ref_pdb))

    # Simulate engine-default Boltz/Protenix chains (X:1..39, Y:1..156).
    renumbered = gemmi.Structure()
    renumbered.name = "ENGINE_RAW"
    m = gemmi.Model(1)
    for src_ch, new_name in (("A", "X"), ("B", "Y")):
        ch_new = gemmi.Chain(new_name)
        for idx, res in enumerate(st[0][src_ch], start=1):
            r_copy = res.clone()
            r_copy.seqid = gemmi.SeqId(str(idx))
            ch_new.add_residue(r_copy)
        m.add_chain(ch_new)
    renumbered.add_model(m)

    remapped, max_drift = remap_canonical_195aa_metadata(renumbered, ref)
    assert max_drift == 0.0
    assert [ch.name for ch in remapped[0]] == ["A", "B"]
    assert next(r.seqid.num for r in remapped[0]["A"]) == 50
    assert [r.seqid.num for r in remapped[0]["A"]][-1] == 88
    assert next(r.seqid.num for r in remapped[0]["B"]) == 16
    assert [r.seqid.num for r in remapped[0]["B"]][-1] == 171


def test_archive_sha256_manifest(tmp_path: Path) -> None:
    """Verify SHA-256 and ZIP CRC verification catches mismatches and missing archives."""
    good_zip = tmp_path / "good.zip"
    with zipfile.ZipFile(good_zip, "w") as zf:
        zf.writestr("target_001.pdb", "END\n")
    good_sha = sha256_file(good_zip)

    results, rate = verify_archive_manifest({"s10": (good_zip, good_sha)})
    assert rate == 1.0
    assert results[0].passed is True and results[0].crc_ok is True

    # Wrong digest or missing file must drop pass_rate < 1.0.
    _, bad_rate = verify_archive_manifest(
        {
            "s10": (good_zip, "0" * 64),
            "missing": (tmp_path / "nope.tar.gz", None),
        }
    )
    assert bad_rate == 0.0


def test_amber_hid_caps_and_missing_chain_a_parity_rev009() -> None:
    """CIVER REV-009: Amber HID preserved in Chain B; ACE excluded from C; missing A fails."""
    ref_pdb = REPO_ROOT / "data/holo_library/receptors_154/7H2O.pdb"
    ref = load_reference_7h2o(ref_pdb)
    st = gemmi.read_structure(str(ref_pdb))
    for res in st[0]["B"]:
        if res.seqid.num == 51:
            res.name = "HID"
    # Add an N-terminal ACE cap that must NOT be placed into ligand Chain C.
    cap = gemmi.Residue()
    cap.name = "ACE"
    cap.seqid = gemmi.SeqId("15")
    at = gemmi.Atom()
    at.name = "CH3"
    at.element = gemmi.Element("C")
    at.pos = gemmi.Position(0.0, 0.0, 0.0)
    cap.add_atom(at)
    st[0]["B"].add_residue(cap)

    remapped, max_drift = remap_canonical_195aa_metadata(st, ref)
    assert max_drift == 0.0
    assert [ch.name for ch in remapped[0]] == ["A", "B"]
    res51 = next(r for r in remapped[0]["B"] if r.seqid.num == 51)
    assert res51.name == "HIS"
    assert remapped.spacegroup_hm == st.spacegroup_hm

    # Removing Chain A must raise SchemaRemapError under strict 195-aa parity.
    st_no_a = st.clone()
    st_no_a[0].remove_chain("A")
    with pytest.raises(SchemaRemapError, match=r"195-aa|NS2B"):
        remap_canonical_195aa_metadata(st_no_a, ref)


def test_truncated_and_empty_targz_rejected_rev012(tmp_path: Path) -> None:
    """CIVER REV-012: truncated mid-stream or empty .tar.gz must fail CRC with rate == 0.0."""
    good_tgz = tmp_path / "good.tar.gz"
    with tarfile.open(good_tgz, "w:gz") as tf:
        for idx in range(2):
            payload = bytes([65 + idx]) * 65536
            info = tarfile.TarInfo(name=f"member_{idx}.pdb")
            info.size = len(payload)
            tf.addfile(info, io.BytesIO(payload))

    res_ok, rate_ok = verify_archive_manifest({"tar": (good_tgz, None)})
    assert res_ok[0].crc_ok is True and rate_ok == 1.0

    # Truncate last 100 bytes -> must fail full stream + gzip CRC check.
    trunc_tgz = tmp_path / "trunc.tar.gz"
    raw_bytes = good_tgz.read_bytes()
    trunc_tgz.write_bytes(raw_bytes[:-100])
    res_bad, rate_bad = verify_archive_manifest({"tar": (trunc_tgz, None)})
    assert res_bad[0].crc_ok is False and rate_bad == 0.0

    # Empty 0-member tar.gz must also fail.
    empty_tgz = tmp_path / "empty.tar.gz"
    with tarfile.open(empty_tgz, "w:gz"):
        pass
    res_emp, rate_emp = verify_archive_manifest({"tar": (empty_tgz, None)})
    assert res_emp[0].crc_ok is False and rate_emp == 0.0
