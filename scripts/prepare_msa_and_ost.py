# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Colab B0-A + Add-On E4: 7H2O-spliced 252-aa MSA Cache, Co-Fold Manifests & OST Parity.

Implements PLAN v3.1 Phase B Step 7 (Colab B0-A + Add-On E4 / RQ-5 / RQ-8):
  1. Constructs the exact 252-aa 7H2O-spliced cis-polyprotein query:
       - cols 1..39   (0:39)   : verbatim 7H2O Chain A:50-88 (39 aa)
       - cols 40..96  (39:96)  : native ZIKV NS2B(89-130)-NS3(1-15) bridge (57 aa)
       - cols 97..252 (96:252) : verbatim 7H2O Chain B:16-171 (156 aa; A56/L92/K107/K169)
  2. Queries ColabFold MMseqs2 API (UniRef30 + ColabFoldDB/EnvDB), or loads --raw-a3m /
     runs --dry-run locally for offline syntax & Gate B0-A verification.
  3. Parses A3M preserving lowercase insertions, filters pairing.a3m strictly to
     non_gap_A >= 20 & non_gap_B >= 80, deduplicates and caps at M <= 2048, strips all
     >DUMMY headers, assigns unique >pair_row_{k:05d} headers (fixing Protenix #368 and
     OpenFold3 #372/#444), routes single-chain hits to full-depth non_pairing.a3m, and
     emits BOTH msa_cache_195aa/ and msa_cache_214aa/ slices with OpenFold3 0.5.1
     symlinks (`colabfold_main.a3m -> non_pairing.a3m`, `colabfold_paired.a3m -> pairing.a3m`).
  4. Emits Protenix 2.0.0 JSONs (0 constraint keys, 0 DMS/SO4 tokens, absolute .a3m
     paths, distinct modelSeeds x 1 sample) and OpenFold3 0.5.1 JSON queries (NOT .yaml;
     top-level `seeds`, `colabfold_{main,paired}.a3m` paths, 0 DMS/SO4 tokens) plus
     anti-bloat `runner.yml` (`use_templates: false`, `use_msa_server: false`, top-level
     `output_writer_settings`) for the 5 P4322 Batch-0 targets plus E5 spot-checks.
  5. Add-On E4: Runs real OpenStructure 2.12.0 `ost compare-ligand-structures`
     (`--lddt-pli --rmsd --radius 4.0 --lddt-lp-radius 15.0 -ml <ligand.sdf>`, plus
     `-rb 2` on 4-chain P43212 crystals `9RGF`/`7IAQ`, extracting `lddt_lp` from
     `rmsd.assigned_scores[i].lddt_lp`) on 10 diverse Bench-142 + Unseen-17 complexes
     and asserts |Scorer_v2 - OST| < 1e-3 across BiSyRMSD, lDDT-PLI, and LDDT-LP.
  6. Enforces all ASSERT Gate B0-A invariants.

Usage:
  # Local dry-run (no network, no OST):
  .pixi/envs/default/bin/python scripts/prepare_msa_and_ost.py --dry-run

  # Full Colab CPU VM run (MMseqs2 API + real OST 2.12.0 parity):
  python scripts/prepare_msa_and_ost.py --work-dir /content/ob1_phase_b --run-e4-ost
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import gemmi
from rdkit import Chem

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

# Exact 7H2O (receptors_154/7H2O.pdb) ordered 195-aa sequences (ME-08)
SEQ_7H2O_A_39 = "DMYIERAGDITWEKDAEVTGNSPRLDVALDESGDFSLVE"
SEQ_BRIDGE_57 = "EDGPPMREIILKVVLMTICGMNPIAIPFAAGAWYVYVKTGKRSGALWDVPAPKEVKK"
SEQ_7H2O_B_156 = (
    "GETTDGVYRVMTRRLLGSTQVGVGVMQEGVFHTMWHVTKGAALRSGEGRLDPYWGDVKQDLVSYCGPWKLDAAWDGLSE"
    "VQLLAVPPGERAKNIQTLPGIFKTKDGDIGAVALDYPAGTSGSPILDKCGRVIGLYGNGVVIKNGSYVSAITQGKRE"
)
SEQ_CIS_252 = SEQ_7H2O_A_39 + SEQ_BRIDGE_57 + SEQ_7H2O_B_156

# Exact 7H2O _entity_poly 214-aa sequences (46 aa + 168 aa)
SEQ_7H2O_A_46_PREFIX = "SMGKSV"  # 6 aa N-term expression flank
SEQ_7H2O_A_46 = SEQ_7H2O_A_46_PREFIX + SEQ_7H2O_A_39 + "E"  # 46 aa (cols 0..40 of cis252)
SEQ_7H2O_B_168_PREFIX = "M"  # 1 aa N-term Met before KEVKK (cols 91..96)
SEQ_7H2O_B_168_SUFFIX = "EETPVE"  # 6 aa C-term expression flank
SEQ_7H2O_B_168 = (
    SEQ_7H2O_B_168_PREFIX + SEQ_CIS_252[91:252] + SEQ_7H2O_B_168_SUFFIX
)  # 1 + 5 + 156 + 6 = 168 aa

BANNED_COFOLD_TOKENS = frozenset({"DMS", "DMSO", "SO4"})
DEFAULT_MMSEQS_URL = "https://api.colabfold.com"

# 5 P4322 Batch-0 targets (Unseen-17 P4322 subset: 3 WT leads + 2 C143S/R107K frags)
BATCH0_P4322_TARGETS: list[dict[str, Any]] = [
    {
        "target_id": "9RM4_A1JHM",
        "pdb_id": "9RM4",
        "comp_id": "A1JHM",
        "construct_group": "WT_P4322_lead",
        "stratum": "lead",
        "smiles_neutral": "CN(C)Cc1ccc(C(=O)Nc2cc(Cl)cc(C(=O)NC(C)(C)CO)c2)[nH]1",
        "smiles_ph48": "C[NH+](C)Cc1ccc(C(=O)Nc2cc(Cl)cc(C(=O)NC(C)(C)CO)c2)[nH]1",
    },
    {
        "target_id": "9RM6_A1JHN",
        "pdb_id": "9RM6",
        "comp_id": "A1JHN",
        "construct_group": "WT_P4322_lead",
        "stratum": "lead",
        "smiles_neutral": "O=C(Nc1ccc2c(c1)CNC2)c1cc(Cl)cc2[nH]ncc12",
        "smiles_ph48": "O=C(Nc1ccc2c(c1)C[NH2+]C2)c1cc(Cl)cc2[nH]ncc12",
    },
    {
        "target_id": "9RM7_A1JHL",
        "pdb_id": "9RM7",
        "comp_id": "A1JHL",
        "construct_group": "WT_P4322_lead",
        "stratum": "lead",
        "smiles_neutral": "Cc1cc([C@H](Nc2ccc3c(c2)CNC3)C(=O)NCC(F)F)cc(C(F)(F)F)c1",
        "smiles_ph48": "Cc1cc([C@H](Nc2ccc3c(c2)C[NH2+]C3)C(=O)NCC(F)F)cc(C(F)(F)F)c1",
    },
    {
        "target_id": "9QS2_A1I9X",
        "pdb_id": "9QS2",
        "comp_id": "A1I9X",
        "construct_group": "C143S_R107K_P4322_frag",
        "stratum": "fragment",
        "smiles_neutral": "Cn1cc(C(=O)NCc2ccccn2)cn1",
        "smiles_ph48": "Cn1cc(C(=O)NCc2ccccn2)cn1",
    },
    {
        "target_id": "9QSP_A1JAB",
        "pdb_id": "9QSP",
        "comp_id": "A1JAB",
        "construct_group": "C143S_R107K_P4322_frag",
        "stratum": "fragment",
        "smiles_neutral": "CC(C)(C)CNc1ccccn1",
        "smiles_ph48": "CC(C)(C)CNc1ccccn1",
    },
]

# E5 SMILES charge / warhead spot-check targets (2 basic P4322 + 1 covalent-like warhead)
E5_WARHEAD_TARGETS: list[dict[str, Any]] = [
    {
        "target_id": "blind_challenge_107",
        "kind": "aldehyde_basic_warhead",
        "smiles_neutral": "CN1CCN(C2CN(C(=O)c3cc(Br)cc(C=O)c3)C2)CC1",
        "smiles_ph48": "C[NH+]1CCN(C2CN(C(=O)c3cc(Br)cc(C=O)c3)C2)CC1",
    },
    {
        "target_id": "blind_challenge_027",
        "kind": "isatin_warhead",
        "smiles_neutral": "O=C1Nc2ccc(Cl)cc2C1=O",
        "smiles_ph48": "O=C1Nc2ccc(Cl)cc2C1=O",
    },
]

# Add-On E4: 10 diverse Bench-142 + Unseen-17 complexes for real OST 2.12.0 parity check
E4_PARITY_COMPLEXES: list[dict[str, str]] = [
    {
        "entry_id": "9RM4_A1JHM",
        "pdb_id": "9RM4",
        "comp_id": "A1JHM",
        "category": "unseen17_p4322_aaa_bbb",
        "reference_biounit": "AU",
    },
    {
        "entry_id": "9RM6_A1JHN",
        "pdb_id": "9RM6",
        "comp_id": "A1JHN",
        "category": "unseen17_p4322_wt_lead",
        "reference_biounit": "AU",
    },
    {
        "entry_id": "9RM7_A1JHL",
        "pdb_id": "9RM7",
        "comp_id": "A1JHL",
        "category": "unseen17_p4322_chiral_S",
        "reference_biounit": "AU",
    },
    {
        "entry_id": "9QS2_A1I9X",
        "pdb_id": "9QS2",
        "comp_id": "A1I9X",
        "category": "unseen17_p4322_c143s_r107k",
        "reference_biounit": "AU",
    },
    {
        "entry_id": "9RGF_A1JF3",
        "pdb_id": "9RGF",
        "comp_id": "A1JF3",
        "category": "unseen17_p43212_4chain_c143s_r107k",
        "reference_biounit": "2",
    },
    {
        "entry_id": "7IAQ_A1CD2",
        "pdb_id": "7IAQ",
        "comp_id": "A1CD2",
        "category": "unseen17_p43212_4chain_c143s",
        "reference_biounit": "2",
    },
    {
        "entry_id": "7H2H_A1AJ4",
        "pdb_id": "7H2H",
        "comp_id": "A1AJ4",
        "category": "bench142_tautomer_frag",
        "reference_biounit": "AU",
    },
    {
        "entry_id": "7I9M_A1B86",
        "pdb_id": "7I9M",
        "comp_id": "A1B86",
        "category": "bench142_symwall_lead",
        "reference_biounit": "AU",
    },
    {
        "entry_id": "5H4I_7HQ",
        "pdb_id": "5H4I",
        "comp_id": "7HQ",
        "category": "bench142_high_p2a_p2p_gap",
        "reference_biounit": "AU",
    },
    {
        "entry_id": "7ZLC_IXU",
        "pdb_id": "7ZLC",
        "comp_id": "IXU",
        "category": "bench142_7aa_sym_lead",
        "reference_biounit": "AU",
    },
]


def verify_7h2o_sequences(rec_7h2o_pdb: Path | None = None) -> None:
    """Assert exact sequence invariants for the 252-aa cis-polyprotein & 195/214-aa slices."""
    assert len(SEQ_7H2O_A_39) == 39
    assert len(SEQ_BRIDGE_57) == 57
    assert len(SEQ_7H2O_B_156) == 156
    assert len(SEQ_CIS_252) == 252
    assert len(SEQ_7H2O_A_46) == 46
    assert len(SEQ_7H2O_B_168) == 168
    assert SEQ_CIS_252[0:39] == SEQ_7H2O_A_39
    assert SEQ_CIS_252[96:252] == SEQ_7H2O_B_156
    # Verify key 7H2O strain residues (B:A56, B:L92 [DGLSE], B:K107, B:K169)
    assert SEQ_7H2O_B_156[56 - 16] == "A", "Expected B:56 = A"
    assert SEQ_7H2O_B_156[92 - 16] == "L", "Expected B:92 = L (DGLSE)"
    assert SEQ_7H2O_B_156[107 - 16] == "K", "Expected B:107 = K"
    assert SEQ_7H2O_B_156[169 - 16] == "K", "Expected B:169 = K"
    if rec_7h2o_pdb is not None and rec_7h2o_pdb.exists():
        st = gemmi.read_structure(str(rec_7h2o_pdb))
        seq_a = gemmi.one_letter_code([r.name for r in st[0]["A"]])
        seq_b = gemmi.one_letter_code([r.name for r in st[0]["B"]])
        assert seq_a == SEQ_7H2O_A_39, f"7H2O Chain A mismatch: {seq_a} != {SEQ_7H2O_A_39}"
        assert seq_b == SEQ_7H2O_B_156, f"7H2O Chain B mismatch: {seq_b} != {SEQ_7H2O_B_156}"


def query_colabfold_mmseqs2(
    query_seq: str,
    out_raw_dir: Path,
    api_url: str = DEFAULT_MMSEQS_URL,
    mode: str = "all",
    poll_interval_s: float = 5.0,
    timeout_s: float = 600.0,
) -> list[Path]:
    """Query ColabFold MMseqs2 API and return extracted raw A3M files."""
    out_raw_dir.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "scienting-openbind-ob1-plan-v3.1"}
    payload = urllib.parse.urlencode(
        {"q": f">zikv_7h2o_cis252\n{query_seq}\n", "mode": mode}
    ).encode("utf-8")
    req = urllib.request.Request(f"{api_url.rstrip('/')}/ticket/msa", data=payload, headers=headers)
    with urllib.request.urlopen(req, timeout=60) as resp:
        ticket = json.loads(resp.read().decode("utf-8"))
    job_id = ticket["id"]
    print(f"[MMseqs2] Submitted job_id={job_id} status={ticket.get('status')} mode={mode}")

    t_start = time.monotonic()
    while True:
        status_req = urllib.request.Request(
            f"{api_url.rstrip('/')}/ticket/{job_id}", headers=headers
        )
        with urllib.request.urlopen(status_req, timeout=60) as resp:
            status_obj = json.loads(resp.read().decode("utf-8"))
        st = status_obj.get("status", "UNKNOWN")
        if st == "COMPLETE":
            break
        if st in ("ERROR", "MAINTENANCE"):
            msg = f"MMseqs2 API returned status={st}: {status_obj}"
            raise RuntimeError(msg)
        if time.monotonic() - t_start > timeout_s:
            msg = f"MMseqs2 API timed out after {timeout_s}s (last status={st})"
            raise TimeoutError(msg)
        time.sleep(poll_interval_s)

    dl_req = urllib.request.Request(
        f"{api_url.rstrip('/')}/result/download/{job_id}", headers=headers
    )
    with urllib.request.urlopen(dl_req, timeout=180) as resp:
        tar_bytes = resp.read()

    tar_path = out_raw_dir / f"mmseqs_{job_id}.tar.gz"
    tar_path.write_bytes(tar_bytes)
    a3m_files: list[Path] = []
    with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:gz") as tf:
        for member in tf.getmembers():
            if member.isfile() and member.name.endswith(".a3m"):
                dest = out_raw_dir / Path(member.name).name
                with tf.extractfile(member) as src:
                    if src is not None:
                        dest.write_bytes(src.read())
                        a3m_files.append(dest)
    if not a3m_files:
        msg = f"No .a3m files extracted from {tar_path}"
        raise RuntimeError(msg)
    return sorted(a3m_files)


def parse_a3m_records(a3m_text: str) -> list[tuple[str, str]]:
    """Parse A3M text into (header_without_gt, sequence) tuples, stripping NULs & comments."""
    records: list[tuple[str, str]] = []
    cur_hdr: str | None = None
    cur_seq: list[str] = []
    for raw_line in a3m_text.replace("\x00", "").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith(">"):
            if cur_hdr is not None:
                records.append((cur_hdr, "".join(cur_seq)))
            cur_hdr = line[1:].strip()
            cur_seq = []
        else:
            cur_seq.append(line)
    if cur_hdr is not None:
        records.append((cur_hdr, "".join(cur_seq)))
    return records


def split_a3m_columns(a3m_seq: str, expected_cols: int) -> tuple[str, list[str]]:
    """Split an A3M sequence into (leading_inserts, per_column_tokens[0..expected_cols-1]).

    Each token in per_column_tokens[i] consists of one match/gap char (uppercase or '-')
    followed by any lowercase insertion characters immediately following column i.
    """
    leading: list[str] = []
    cols: list[str] = []
    for ch in a3m_seq:
        if ch.islower():
            if cols:
                cols[-1] += ch
            else:
                leading.append(ch)
        elif ch.isupper() or ch == "-":
            cols.append(ch)
        else:
            continue
    if len(cols) != expected_cols:
        msg = f"A3M row has {len(cols)} aligned columns, expected {expected_cols}"
        raise ValueError(msg)
    return "".join(leading), cols


def slice_a3m_row(
    cols: list[str],
    start: int,
    end: int,
    prefix_pad: str = "",
    suffix_pad: str = "",
    keep_inserts: bool = True,
) -> tuple[str, str, int]:
    """Slice aligned A3M columns [start:end], returning (a3m_str, match_only_str, non_gap_count)."""
    sub = cols[start:end]
    match_chars = [tok[0] for tok in sub]
    non_gap = sum(1 for c in match_chars if c != "-")
    if keep_inserts:
        # Drop trailing inserts on the final column so slices terminate cleanly
        sliced = [sub[i] if i < len(sub) - 1 else sub[i][0] for i in range(len(sub))]
        a3m_str = prefix_pad + "".join(sliced) + suffix_pad
    else:
        a3m_str = prefix_pad + "".join(match_chars) + suffix_pad
    match_str = prefix_pad + "".join(match_chars) + suffix_pad
    return a3m_str, match_str, non_gap


def build_synthetic_dryrun_a3m(n_paired: int = 32, n_unpaired_b: int = 12) -> str:
    """Generate a deterministic mock 252-aa A3M exercising all filters, inserts, and edge cases."""
    lines = [">zikv_7h2o_cis252", SEQ_CIS_252]
    # Add a bad >DUMMY row that must be dropped
    lines.extend([">DUMMY_SHOULD_BE_DROPPED", "-" * 252])
    # Add a Chain-A-gapped row (non_gap_A = 10 < 20) that must be excluded from pairing.a3m
    lines.extend([">short_A_row", "-" * 29 + SEQ_CIS_252[29:]])
    # Add a Chain-B-gapped row (non_gap_B = 50 < 80) that must be excluded from pairing.a3m
    lines.extend([">short_B_row", SEQ_CIS_252[:146] + "-" * 106])
    # Add valid paired homologs (including lowercase insertions and a deliberate duplicate)
    aa_sub = {"A": "S", "V": "I", "L": "M", "K": "R", "D": "E", "G": "A", "T": "S"}
    for i in range(n_paired):
        chars = list(SEQ_CIS_252)
        p_a = (i * 3) % 39
        p_b = 96 + ((i * 7) % 156)
        chars[p_a] = aa_sub.get(chars[p_a], "A")
        chars[p_b] = aa_sub.get(chars[p_b], "V")
        if i % 4 == 0:
            chars[p_a] = chars[p_a] + "gg"  # lowercase insertion test
        if i % 5 == 0:
            chars[10] = "-"  # small gap still >= 20 non-gap in A
        seq_str = "".join(chars)
        lines.extend([">homolog_dup_hdr", seq_str])  # duplicate header test!
        if i == 0:
            # Exact sequence duplicate to test deduplication
            lines.extend([">homolog_exact_dup", seq_str])
    # Add unpaired B-only hits (valid for chain_B/non_pairing.a3m only)
    for j in range(n_unpaired_b):
        chars = ["-"] * 96 + list(SEQ_7H2O_B_156)
        idx_b = 96 + ((j * 5) % 156)
        chars[idx_b] = aa_sub.get(chars[idx_b], "L")
        lines.extend([f">ns3_only_{j:03d}", "".join(chars)])
    return "\n".join(lines) + "\n"


def compile_msa_caches(
    raw_a3m_texts: list[str],
    out_dir: Path,
    max_paired_rows: int = 2048,
    min_non_gap_a: int = 20,
    min_non_gap_b: int = 80,
) -> dict[str, Any]:
    """Filter raw 252-aa A3Ms and emit both msa_cache_195aa/ and msa_cache_214aa/."""
    all_records: list[tuple[str, str]] = []
    for txt in raw_a3m_texts:
        all_records.extend(parse_a3m_records(txt))
    if not all_records:
        msg = "No A3M records found in input"
        raise ValueError(msg)

    # Row 0 is strictly the exact 252-aa 7H2O-spliced query
    paired_195_a: list[tuple[str, str]] = [(">pair_row_00000", SEQ_7H2O_A_39)]
    paired_195_b: list[tuple[str, str]] = [(">pair_row_00000", SEQ_7H2O_B_156)]
    paired_214_a: list[tuple[str, str]] = [(">pair_row_00000", SEQ_7H2O_A_46)]
    paired_214_b: list[tuple[str, str]] = [(">pair_row_00000", SEQ_7H2O_B_168)]

    unpaired_195_a: list[tuple[str, str]] = [(">query_A_195", SEQ_7H2O_A_39)]
    unpaired_195_b: list[tuple[str, str]] = [(">query_B_195", SEQ_7H2O_B_156)]
    unpaired_214_a: list[tuple[str, str]] = [(">query_A_214", SEQ_7H2O_A_46)]
    unpaired_214_b: list[tuple[str, str]] = [(">query_B_214", SEQ_7H2O_B_168)]

    seen_paired: set[tuple[str, str]] = {(SEQ_7H2O_A_39, SEQ_7H2O_B_156)}
    seen_unp_a: set[str] = {SEQ_7H2O_A_39}
    seen_unp_b: set[str] = {SEQ_7H2O_B_156}

    min_obs_ng_a = 39
    min_obs_ng_b = 156
    n_dummy_skipped = 0
    n_malformed_skipped = 0

    for hdr, seq in all_records:
        if "DUMMY" in hdr.upper():
            n_dummy_skipped += 1
            continue
        try:
            _, cols = split_a3m_columns(seq, expected_cols=252)
        except ValueError:
            n_malformed_skipped += 1
            continue

        a195_a3m, a195_m, ng_a = slice_a3m_row(cols, 0, 39)
        b195_a3m, b195_m, ng_b = slice_a3m_row(cols, 96, 252)
        a214_a3m, _, _ = slice_a3m_row(cols, 0, 40, prefix_pad="-" * 6)
        b214_a3m, _, _ = slice_a3m_row(cols, 91, 252, prefix_pad="-", suffix_pad="-" * 6)

        if ng_a >= min_non_gap_a and ng_b >= min_non_gap_b:
            key = (a195_m, b195_m)
            if key not in seen_paired and len(paired_195_a) < max_paired_rows:
                seen_paired.add(key)
                k = len(paired_195_a)
                phdr = f">pair_row_{k:05d}"
                paired_195_a.append((phdr, a195_a3m))
                paired_195_b.append((phdr, b195_a3m))
                paired_214_a.append((phdr, a214_a3m))
                paired_214_b.append((phdr, b214_a3m))
                min_obs_ng_a = min(min_obs_ng_a, ng_a)
                min_obs_ng_b = min(min_obs_ng_b, ng_b)

        if ng_a >= min_non_gap_a and a195_m not in seen_unp_a:
            seen_unp_a.add(a195_m)
            idx_a = len(unpaired_195_a)
            unpaired_195_a.append((f">unpair_A_{idx_a:06d}", a195_a3m))
            unpaired_214_a.append((f">unpair_A_{idx_a:06d}", a214_a3m))

        if ng_b >= min_non_gap_b and b195_m not in seen_unp_b:
            seen_unp_b.add(b195_m)
            idx_b = len(unpaired_195_b)
            unpaired_195_b.append((f">unpair_B_{idx_b:06d}", b195_a3m))
            unpaired_214_b.append((f">unpair_B_{idx_b:06d}", b214_a3m))

    def _write_a3m(path: Path, rows: list[tuple[str, str]]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(f"{h}\n{s}\n" for h, s in rows))

    cache_195 = out_dir / "msa_cache_195aa"
    cache_214 = out_dir / "msa_cache_214aa"
    _write_a3m(cache_195 / "chain_A" / "pairing.a3m", paired_195_a)
    _write_a3m(cache_195 / "chain_A" / "non_pairing.a3m", unpaired_195_a)
    _write_a3m(cache_195 / "chain_B" / "pairing.a3m", paired_195_b)
    _write_a3m(cache_195 / "chain_B" / "non_pairing.a3m", unpaired_195_b)

    _write_a3m(cache_214 / "chain_A" / "pairing.a3m", paired_214_a)
    _write_a3m(cache_214 / "chain_A" / "non_pairing.a3m", unpaired_214_a)
    _write_a3m(cache_214 / "chain_B" / "pairing.a3m", paired_214_b)
    _write_a3m(cache_214 / "chain_B" / "non_pairing.a3m", unpaired_214_b)

    # Emit OpenFold3 0.5.1 filename-stem symlinks in BOTH 195aa and 214aa caches
    ensure_of3_msa_symlinks(cache_195)
    ensure_of3_msa_symlinks(cache_214)

    summary = {
        "n_raw_records": len(all_records),
        "n_dummy_skipped": n_dummy_skipped,
        "n_malformed_skipped": n_malformed_skipped,
        "n_rows_A": len(paired_195_a),
        "n_rows_B": len(paired_195_b),
        "n_unpaired_A": len(unpaired_195_a),
        "n_unpaired_B": len(unpaired_195_b),
        "min_non_gap_A": min_obs_ng_a,
        "min_non_gap_B": min_obs_ng_b,
        "of3_symlinks_created": True,
        "msa_cache_195aa": str(cache_195.resolve()),
        "msa_cache_214aa": str(cache_214.resolve()),
        "relative_195aa": "msa_cache_195aa",
        "relative_214aa": "msa_cache_214aa",
    }
    (cache_195 / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
    (cache_214 / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def ensure_of3_msa_symlinks(msa_cache_dir: Path) -> None:
    """Create OpenFold3 0.5.1 stem symlinks in chain_A/ and chain_B/ of an MSA cache."""
    for ch in ("chain_A", "chain_B"):
        ch_dir = msa_cache_dir / ch
        if not ch_dir.exists():
            continue
        for link_name, target_name in (
            ("colabfold_main.a3m", "non_pairing.a3m"),
            ("colabfold_paired.a3m", "pairing.a3m"),
        ):
            target = ch_dir / target_name
            link = ch_dir / link_name
            if not target.exists():
                msg = f"Missing MSA target for OpenFold3 symlink: {target}"
                raise FileNotFoundError(msg)
            if link.is_symlink() or link.exists():
                link.unlink()
            link.symlink_to(target_name)


def write_of3_runner_yaml(
    runner_yaml_path: Path,
    seeds: list[int],
    precision: str = "32-true",
) -> Path:
    """Write anti-bloat OpenFold3 0.5.1 runner.yml with top-level output_writer_settings."""
    runner_yaml_path.parent.mkdir(parents=True, exist_ok=True)
    seeds_str = ", ".join(str(int(s)) for s in seeds)
    yaml_text = "\n".join(
        [
            "experiment_settings:",
            f"  seeds: [{seeds_str}]",
            "  skip_existing: true",
            "  use_msa_server: false",
            "  use_templates: false",
            "output_writer_settings:",
            "  write_full_confidence_scores: false",
            "  write_latent_outputs: false",
            "pl_trainer_args:",
            f'  precision: "{precision}"',
        ]
    )
    runner_yaml_path.write_text(yaml_text + "\n")
    return runner_yaml_path


def emit_cofold_manifests(
    out_dir: Path,
    msa_summary: dict[str, Any],
    protenix_seeds: list[int] | None = None,
    of3_seeds: list[int] | None = None,
    of3_precision: str = "32-true",
) -> dict[str, Any]:
    """Emit Protenix 2.0.0 JSONs (0 constraints) & OpenFold3 0.5.1 JSON queries + runner.yml."""
    if protenix_seeds is None:
        protenix_seeds = [101, 202]  # 2 distinct seeds x 1 sample for Batch-0 (10 for Stage-2)
    if of3_seeds is None:
        of3_seeds = [101]  # 1 seed x 2 samples = 2 runs/target for Batch-0 (5 x 2 = 10 for Stage-2)

    p_dir = out_dir / "protenix_inputs"
    o_dir = out_dir / "openfold3_inputs"
    p_dir.mkdir(parents=True, exist_ok=True)
    o_dir.mkdir(parents=True, exist_ok=True)

    # Emit companion runner.yml with use_templates: false and top-level output_writer_settings
    runner_yaml_path = write_of3_runner_yaml(
        o_dir / "runner.yml", seeds=list(of3_seeds), precision=of3_precision
    )

    protenix_files: list[str] = []
    of3_files: list[str] = []

    constructs = [
        ("195aa", SEQ_7H2O_A_39, SEQ_7H2O_B_156, Path(msa_summary["msa_cache_195aa"])),
        ("214aa", SEQ_7H2O_A_46, SEQ_7H2O_B_168, Path(msa_summary["msa_cache_214aa"])),
    ]

    # Build combined job list: 5 P4322 targets (neutral) + E5 pH4.8/warhead spot-checks
    job_specs: list[dict[str, Any]] = []
    for t in BATCH0_P4322_TARGETS:
        job_specs.append(
            {
                "job_name": t["target_id"],
                "target_id": t["target_id"],
                "smiles": t["smiles_neutral"],
                "smiles_variant": "neutral_input",
                "constructs": ("195aa", "214aa"),
            }
        )
        if t["target_id"] in ("9RM4_A1JHM", "9RM6_A1JHN"):
            job_specs.append(
                {
                    "job_name": f"{t['target_id']}_ph48",
                    "target_id": t["target_id"],
                    "smiles": t["smiles_ph48"],
                    "smiles_variant": "smiles_ph48",
                    "constructs": ("195aa",),
                }
            )
    for w in E5_WARHEAD_TARGETS:
        job_specs.append(
            {
                "job_name": f"{w['target_id']}_neutral",
                "target_id": w["target_id"],
                "smiles": w["smiles_neutral"],
                "smiles_variant": "neutral_input",
                "constructs": ("195aa",),
            }
        )
        if w["smiles_ph48"] != w["smiles_neutral"]:
            job_specs.append(
                {
                    "job_name": f"{w['target_id']}_ph48",
                    "target_id": w["target_id"],
                    "smiles": w["smiles_ph48"],
                    "smiles_variant": "smiles_ph48",
                    "constructs": ("195aa",),
                }
            )

    for cname, seq_a, seq_b, cache_dir in constructs:
        ensure_of3_msa_symlinks(cache_dir)
        msa_a_dir = str((cache_dir / "chain_A").resolve())
        msa_b_dir = str((cache_dir / "chain_B").resolve())
        msa_a_pair = str((cache_dir / "chain_A" / "pairing.a3m").resolve())
        msa_a_unp = str((cache_dir / "chain_A" / "non_pairing.a3m").resolve())
        msa_b_pair = str((cache_dir / "chain_B" / "pairing.a3m").resolve())
        msa_b_unp = str((cache_dir / "chain_B" / "non_pairing.a3m").resolve())
        # OpenFold3 0.5.1 requires colabfold_main.a3m & colabfold_paired.a3m stems
        msa_a_of3_main = str((cache_dir / "chain_A" / "colabfold_main.a3m").absolute())
        msa_a_of3_paired = str((cache_dir / "chain_A" / "colabfold_paired.a3m").absolute())
        msa_b_of3_main = str((cache_dir / "chain_B" / "colabfold_main.a3m").absolute())
        msa_b_of3_paired = str((cache_dir / "chain_B" / "colabfold_paired.a3m").absolute())

        for job in job_specs:
            if cname not in job["constructs"]:
                continue
            smi = job["smiles"]
            assert Chem.MolFromSmiles(smi) is not None, f"Invalid SMILES: {smi}"
            stem = f"{job['job_name']}_{cname}"

            # 1) Protenix 2.0.0 JSON (ZERO constraint keys, ZERO DMS/SO4 tokens)
            protenix_payload = [
                {
                    "name": stem,
                    "modelSeeds": list(protenix_seeds),
                    "sequences": [
                        {
                            "proteinChain": {
                                "sequence": seq_a,
                                "count": 1,
                                "msa": {
                                    "precomputed_msa_dir": msa_a_dir,
                                    "pairedMsaPath": msa_a_pair,
                                    "unpairedMsaPath": msa_a_unp,
                                    "pairing_db": "uniref100",
                                },
                            }
                        },
                        {
                            "proteinChain": {
                                "sequence": seq_b,
                                "count": 1,
                                "msa": {
                                    "precomputed_msa_dir": msa_b_dir,
                                    "pairedMsaPath": msa_b_pair,
                                    "unpairedMsaPath": msa_b_unp,
                                    "pairing_db": "uniref100",
                                },
                            }
                        },
                        {
                            "ligand": {
                                "ligand": smi,
                                "count": 1,
                            }
                        },
                    ],
                }
            ]
            p_path = p_dir / f"{stem}.json"
            p_path.write_text(json.dumps(protenix_payload, indent=2) + "\n")
            protenix_files.append(str(p_path))

            # 2) OpenFold3 0.5.1 JSON query (InferenceQuerySet.from_json() schema:
            #    top-level seeds, colabfold_{main,paired}.a3m symlinks; use_templates=false
            #    enforced via runner.yml + CLI --use_templates false)
            of3_payload = {
                "seeds": list(of3_seeds),
                "queries": {
                    stem: {
                        "use_msas": True,
                        "use_paired_msas": True,
                        "chains": [
                            {
                                "molecule_type": "protein",
                                "chain_ids": ["A"],
                                "sequence": seq_a,
                                "main_msa_file_paths": [msa_a_of3_main],
                                "paired_msa_file_paths": [msa_a_of3_paired],
                            },
                            {
                                "molecule_type": "protein",
                                "chain_ids": ["B"],
                                "sequence": seq_b,
                                "main_msa_file_paths": [msa_b_of3_main],
                                "paired_msa_file_paths": [msa_b_of3_paired],
                            },
                            {
                                "molecule_type": "ligand",
                                "chain_ids": ["C"],
                                "smiles": smi,
                            },
                        ],
                    }
                },
            }
            o_path = o_dir / f"{stem}.json"
            o_path.write_text(json.dumps(of3_payload, indent=2) + "\n")
            of3_files.append(str(o_path))

    return {
        "n_protenix_jsons": len(protenix_files),
        "n_of3_jsons": len(of3_files),
        "of3_runner_yaml": str(runner_yaml_path),
        "protenix_files": protenix_files,
        "of3_files": of3_files,
    }


def _find_key_recursive(obj: Any, forbidden_substrings: tuple[str, ...]) -> list[str]:
    hits: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            kl = str(k).lower()
            if any(sub in kl for sub in forbidden_substrings):
                hits.append(str(k))
            hits.extend(_find_key_recursive(v, forbidden_substrings))
    elif isinstance(obj, list):
        for item in obj:
            hits.extend(_find_key_recursive(item, forbidden_substrings))
    return hits


def _count_banned_cofold_tokens(obj: Any) -> int:
    cnt = 0
    if isinstance(obj, dict):
        for k, v in obj.items():
            if str(k).lower() in ("ccd", "ccdcode", "ccd_codes", "ligand", "comp_id"):
                if isinstance(v, str) and v.strip().upper() in BANNED_COFOLD_TOKENS:
                    cnt += 1
                elif isinstance(v, list):
                    cnt += sum(1 for x in v if str(x).strip().upper() in BANNED_COFOLD_TOKENS)
            cnt += _count_banned_cofold_tokens(v)
    elif isinstance(obj, list):
        for item in obj:
            cnt += _count_banned_cofold_tokens(item)
    return cnt


def _locate_raw_cif(pdb_id: str, repo_root: Path) -> Path:
    pid_low = pdb_id.lower()
    cand = repo_root / "data" / "raw" / "openbind1_inputs" / "files" / f"pdb_0000{pid_low}.cif.gz"
    if cand.exists():
        return cand
    matches = list(
        (repo_root / "data" / "holo_library" / "mmcif_categorized").rglob(
            f"{pdb_id.upper()}_*.cif.gz"
        )
    )
    if matches:
        return matches[0]
    msg = f"Could not locate raw mmCIF for {pdb_id}"
    raise FileNotFoundError(msg)


def _write_flavor4_complex(rec_pdb: Path, lig_mol: Chem.Mol, out_pdb: Path) -> None:
    """Serialize Track-A receptor (A, B with 2 TERs) + Chain C LIG (flavor=4)."""
    rec_lines = [
        ln
        for ln in rec_pdb.read_text().splitlines()
        if ln.startswith(("ATOM  ", "TER")) and not ln.startswith("END")
    ]
    # Ensure exact 2 TERs (after A and after B) before Chain C
    mol_no_h = Chem.RemoveAllHs(Chem.Mol(lig_mol))
    for atom in mol_no_h.GetAtoms():
        info = Chem.AtomPDBResidueInfo()
        info.SetName(f" {atom.GetSymbol():<3s}"[:4])
        info.SetResidueName("LIG")
        info.SetChainId("C")
        info.SetResidueNumber(1)
        info.SetIsHeteroAtom(True)
        atom.SetMonomerInfo(info)
    lig_block = Chem.MolToPDBBlock(mol_no_h, flavor=4)
    lig_lines = [
        ln for ln in lig_block.splitlines() if ln.startswith(("HETATM", "ATOM  ", "CONECT"))
    ]
    out_pdb.parent.mkdir(parents=True, exist_ok=True)
    out_pdb.write_text("\n".join(rec_lines + lig_lines + ["END"]) + "\n")


def run_addon_e4_ost_parity(
    out_dir: Path,
    repo_root: Path = ROOT,
    ost_bin: str = "ost",
) -> dict[str, Any]:
    """Add-On E4: Run real OpenStructure 2.12.0 `ost compare-ligand-structures` on 10 complexes."""
    ost_exe = shutil.which(ost_bin)
    if ost_exe is None:
        msg = (
            f"OpenStructure CLI '{ost_bin}' not found on PATH. "
            "Install via `micromamba create -y -p /content/ost_env -c conda-forge -c bioconda "
            "openstructure` on Colab before passing --run-e4-ost."
        )
        raise FileNotFoundError(msg)

    from scienting.openbind1.scoring import (
        compute_bisy_rmsd_and_lddt_pli,
        compute_lddt_lp,
        extract_ligand_mol_from_structure,
    )
    from scienting.openbind1.triage import _load_structure

    rec_7h2o = repo_root / "data" / "holo_library" / "receptors_154" / "7H2O.pdb"
    aligned_dir = repo_root / "data" / "holo_library" / "aligned_s1_ligands"
    st_7h2o = _load_structure(rec_7h2o)

    e4_dir = out_dir / "ost_parity"
    e4_dir.mkdir(parents=True, exist_ok=True)

    # Load canonical SMILES from targets.csv + unseen17_manifest.csv
    import pandas as pd

    smi_map: dict[str, str] = {}
    t_csv = repo_root / "data" / "benchmark_142" / "targets.csv"
    if t_csv.exists():
        for _, r in pd.read_csv(t_csv).iterrows():
            smi_map[str(r["target_id"])] = str(r["smiles"])
    u17_csv = repo_root / "data" / "benchmark_142" / "unseen17_manifest.csv"
    if u17_csv.exists():
        for _, r in pd.read_csv(u17_csv).iterrows():
            smi_map[str(r["entry_id"])] = str(r["canonical_smiles"])

    rows: list[dict[str, Any]] = []
    for item in E4_PARITY_COMPLEXES:
        eid = item["entry_id"]
        pid = item["pdb_id"]
        cid = item["comp_id"]
        ref_biounit = item.get("reference_biounit", "AU")
        raw_cif = _locate_raw_cif(pid, repo_root)
        ref_cif_unpacked = e4_dir / f"{eid}_ref.cif"
        if raw_cif.suffix == ".gz":
            with gzip.open(raw_cif, "rb") as gz_in:
                ref_cif_unpacked.write_bytes(gz_in.read())
        else:
            shutil.copyfile(raw_cif, ref_cif_unpacked)

        aligned_sdf = aligned_dir / f"{eid}.sdf"
        pred_mol = Chem.MolFromMolFile(str(aligned_sdf), removeHs=True)
        if pred_mol is None:
            msg = f"Failed to load aligned ligand SDF: {aligned_sdf}"
            raise ValueError(msg)

        pred_pdb = e4_dir / f"{eid}_pred_7h2o.pdb"
        _write_flavor4_complex(rec_7h2o, pred_mol, pred_pdb)

        # 1) Local Scorer v2 (OST 2.12.0 parity: add_mdl_contacts=True, pocket_mode="p2p")
        ref_st = _load_structure(raw_cif)
        ref_mol, _ = extract_ligand_mol_from_structure(ref_st, cid, smi_map[eid])
        v2_bisy, v2_pli = compute_bisy_rmsd_and_lddt_pli(
            ref_st, ref_mol, st_7h2o, pred_mol, bs_radius=4.0, add_mdl_contacts=True
        )
        v2_lp = compute_lddt_lp(
            ref_st,
            st_7h2o,
            ref_mol=ref_mol,
            bs_radius=4.0,
            symmetric_swaps=True,
            penalize_missing=True,
            pocket_mode="p2p",
        )

        # 2) Real OpenStructure 2.12.0 `ost compare-ligand-structures`
        #    Note: no `--lddt-lp` flag in OST 2.12.0; lddt_lp is returned in
        #    rmsd.assigned_scores[i].lddt_lp via `--rmsd --radius 4.0 --lddt-lp-radius 15.0`.
        #    PDB models require `-ml <ligand.sdf>`; 4-chain P43212 crystals require `-rb 2`.
        ost_json = e4_dir / f"{eid}_ost.json"
        cmd = [
            ost_exe,
            "compare-ligand-structures",
            "-m",
            str(pred_pdb),
            "-ml",
            str(aligned_sdf),
            "-r",
            str(ref_cif_unpacked),
            "--lddt-pli",
            "--rmsd",
            "--radius",
            "4.0",
            "--lddt-lp-radius",
            "15.0",
            "--fault-tolerant",
            "-o",
            str(ost_json),
        ]
        if ref_biounit and ref_biounit.upper() != "AU":
            cmd.extend(["-rb", str(ref_biounit)])

        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0 or not ost_json.exists():
            msg = f"OST failed on {eid} (rc={proc.returncode}): {proc.stderr}"
            raise RuntimeError(msg)

        ost_data = json.loads(ost_json.read_text())

        def _extract_ost_metric(
            entries: list[dict[str, Any]], key: str, target_comp: str = cid
        ) -> float:
            for ent in entries:
                ref_lig = str(ent.get("reference_ligand", ""))
                if target_comp in ref_lig or len(entries) == 1:
                    return float(ent[key])
            return float(entries[0][key])

        rmsd_entries = ost_data.get("rmsd", {}).get("assigned_scores", [])
        pli_entries = ost_data.get("lddt_pli", {}).get("assigned_scores", [])
        ost_bisy = _extract_ost_metric(rmsd_entries, "score")
        ost_pli = _extract_ost_metric(pli_entries, "score")
        ost_lp = _extract_ost_metric(rmsd_entries, "lddt_lp")

        rows.append(
            {
                "entry_id": eid,
                "category": item["category"],
                "reference_biounit": ref_biounit,
                "scorer_v2_bisy_rmsd": round(float(v2_bisy), 6),
                "ost_bisy_rmsd": round(ost_bisy, 6),
                "abs_diff_bisy_rmsd": round(abs(float(v2_bisy) - ost_bisy), 6),
                "scorer_v2_lddt_pli": round(float(v2_pli), 6),
                "ost_lddt_pli": round(ost_pli, 6),
                "abs_diff_lddt_pli": round(abs(float(v2_pli) - ost_pli), 6),
                "scorer_v2_lddt_lp": round(float(v2_lp), 6),
                "ost_lddt_lp": round(ost_lp, 6),
                "abs_diff_lddt_lp": round(abs(float(v2_lp) - ost_lp), 6),
            }
        )

    max_diff_lp = max(r["abs_diff_lddt_lp"] for r in rows)
    max_diff_bisy = max(r["abs_diff_bisy_rmsd"] for r in rows)
    max_diff_pli = max(r["abs_diff_lddt_pli"] for r in rows)
    report = {
        "n_complexes": len(rows),
        "max_abs_diff_scorer_v2_vs_ost_lddt_lp": round(max_diff_lp, 6),
        "max_abs_diff_bisy_rmsd": round(max_diff_bisy, 6),
        "max_abs_diff_lddt_pli": round(max_diff_pli, 6),
        "rows": rows,
    }
    (out_dir / "ost_parity_report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def assert_gate_b0a(
    out_dir: Path,
    manifest_info: dict[str, Any],
    e4_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Enforce all ASSERT Gate B0-A invariants directly from files on disk."""
    pair_a_recs = parse_a3m_records(
        (out_dir / "msa_cache_195aa" / "chain_A" / "pairing.a3m").read_text()
    )
    pair_b_recs = parse_a3m_records(
        (out_dir / "msa_cache_195aa" / "chain_B" / "pairing.a3m").read_text()
    )
    pair_a214 = parse_a3m_records(
        (out_dir / "msa_cache_214aa" / "chain_A" / "pairing.a3m").read_text()
    )
    pair_b214 = parse_a3m_records(
        (out_dir / "msa_cache_214aa" / "chain_B" / "pairing.a3m").read_text()
    )

    n_rows_a = len(pair_a_recs)
    n_rows_b = len(pair_b_recs)
    hdrs_a = [h for h, _ in pair_a_recs]
    hdrs_b = [h for h, _ in pair_b_recs]
    n_dummy_headers = sum(1 for h in hdrs_a + hdrs_b if "DUMMY" in h.upper())
    n_unique_headers = len(set(hdrs_a))

    row0_a = pair_a_recs[0][1]
    row0_b = pair_b_recs[0][1]
    min_ng_a = min(sum(1 for c in s if c.isupper()) for _, s in pair_a_recs)
    min_ng_b = min(sum(1 for c in s if c.isupper()) for _, s in pair_b_recs)

    # Verify OpenFold3 colabfold_{main,paired}.a3m symlinks in BOTH 195aa and 214aa caches
    of3_symlinks_ok = True
    for cache_name in ("msa_cache_195aa", "msa_cache_214aa"):
        for ch in ("chain_A", "chain_B"):
            ch_dir = out_dir / cache_name / ch
            main_link = ch_dir / "colabfold_main.a3m"
            pair_link = ch_dir / "colabfold_paired.a3m"
            if not (
                main_link.is_symlink()
                and main_link.resolve() == (ch_dir / "non_pairing.a3m").resolve()
                and pair_link.is_symlink()
                and pair_link.resolve() == (ch_dir / "pairing.a3m").resolve()
            ):
                of3_symlinks_ok = False

    # Audit every emitted Protenix JSON and OpenFold3 JSON + runner.yml
    n_protenix_constraint_keys = 0
    n_dms_so4_cofold_tokens = 0
    for pfile in manifest_info["protenix_files"]:
        data = json.loads(Path(pfile).read_text())
        n_protenix_constraint_keys += len(_find_key_recursive(data, ("constraint", "pocket")))
        n_dms_so4_cofold_tokens += _count_banned_cofold_tokens(data)

    n_of3_schema_errors = 0
    for ofile in manifest_info["of3_files"]:
        op = Path(ofile)
        if op.suffix != ".json":
            n_of3_schema_errors += 1
            continue
        odata = json.loads(op.read_text())
        n_dms_so4_cofold_tokens += _count_banned_cofold_tokens(odata)
        if not isinstance(odata.get("seeds"), list) or not odata["seeds"]:
            n_of3_schema_errors += 1
        queries = odata.get("queries", {})
        if not isinstance(queries, dict) or not queries:
            n_of3_schema_errors += 1
        for qval in queries.values():
            if "use_templates" in qval:
                # OpenFold3 0.5.1 InferenceQuerySet Query has no use_templates field
                n_of3_schema_errors += 1
            for ch_obj in qval.get("chains", []):
                if ch_obj.get("molecule_type") == "protein":
                    for mp in ch_obj.get("main_msa_file_paths", []):
                        if not str(mp).endswith("colabfold_main.a3m"):
                            n_of3_schema_errors += 1
                    for pp in ch_obj.get("paired_msa_file_paths", []):
                        if not str(pp).endswith("colabfold_paired.a3m"):
                            n_of3_schema_errors += 1
                elif ch_obj.get("molecule_type") == "ligand" and (
                    not isinstance(ch_obj.get("smiles"), str) or not ch_obj["smiles"]
                ):
                    n_of3_schema_errors += 1

    runner_yaml_path = Path(manifest_info["of3_runner_yaml"])
    runner_txt = runner_yaml_path.read_text() if runner_yaml_path.exists() else ""
    of3_runner_yaml_ok = (
        "use_templates: false" in runner_txt
        and "use_msa_server: false" in runner_txt
        and "\noutput_writer_settings:\n" in runner_txt
    )

    # ASSERT Gate B0-A
    assert 1 <= n_rows_a == n_rows_b <= 2048, f"Row count mismatch: A={n_rows_a}, B={n_rows_b}"
    assert len(pair_a214) == n_rows_a and len(pair_b214) == n_rows_b
    assert hdrs_a == hdrs_b, "Pairing header order mismatch between Chain A and Chain B"
    assert n_dummy_headers == 0, f"Found {n_dummy_headers} >DUMMY headers"
    assert n_unique_headers == n_rows_a, f"Duplicate headers: {n_unique_headers} != {n_rows_a}"
    assert row0_a == SEQ_7H2O_A_39 and row0_b == SEQ_7H2O_B_156
    assert pair_a214[0][1] == SEQ_7H2O_A_46 and pair_b214[0][1] == SEQ_7H2O_B_168
    assert min_ng_a >= 20 and min_ng_b >= 80, (
        f"Non-gap threshold violated: A={min_ng_a}, B={min_ng_b}"
    )
    assert of3_symlinks_ok, "Missing colabfold_{main,paired}.a3m symlinks in 195aa/214aa!"
    assert n_protenix_constraint_keys == 0, f"Found {n_protenix_constraint_keys} constraint keys!"
    assert n_dms_so4_cofold_tokens == 0, f"Found {n_dms_so4_cofold_tokens} DMS/SO4 tokens!"
    assert n_of3_schema_errors == 0, f"Found {n_of3_schema_errors} OpenFold3 JSON schema errors!"
    assert of3_runner_yaml_ok, "OpenFold3 runner.yml missing required top-level settings!"

    gate_report: dict[str, Any] = {
        "n_rows_A": n_rows_a,
        "n_rows_B": n_rows_b,
        "n_dummy_headers": n_dummy_headers,
        "n_unique_headers": n_unique_headers,
        "row0_A_exact_7h2o": row0_a == SEQ_7H2O_A_39,
        "row0_B_exact_7h2o": row0_b == SEQ_7H2O_B_156,
        "min_non_gap_A": min_ng_a,
        "min_non_gap_B": min_ng_b,
        "of3_msa_symlinks_195_and_214_ok": of3_symlinks_ok,
        "n_protenix_constraint_keys": n_protenix_constraint_keys,
        "n_dms_so4_cofold_tokens": n_dms_so4_cofold_tokens,
        "n_of3_schema_errors": n_of3_schema_errors,
        "of3_runner_yaml_ok": of3_runner_yaml_ok,
    }

    if e4_report is not None:
        max_lp = float(e4_report["max_abs_diff_scorer_v2_vs_ost_lddt_lp"])
        max_bisy = float(e4_report["max_abs_diff_bisy_rmsd"])
        max_pli = float(e4_report["max_abs_diff_lddt_pli"])
        assert e4_report["n_complexes"] == 10
        assert max_lp < 1e-3, f"OST LDDT-LP parity diff {max_lp} >= 1e-3"
        assert max_bisy < 1e-3, f"OST BiSyRMSD parity diff {max_bisy} >= 1e-3"
        assert max_pli < 1e-3, f"OST lDDT-PLI parity diff {max_pli} >= 1e-3"
        gate_report["e4_ost_parity_pass"] = True
        gate_report["max_abs_diff_scorer_v2_vs_ost_lddt_lp"] = max_lp
        gate_report["max_abs_diff_bisy_rmsd"] = max_bisy
        gate_report["max_abs_diff_lddt_pli"] = max_pli
    else:
        gate_report["e4_ost_parity_pass"] = None  # skipped in dry-run

    return gate_report


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Colab B0-A (MSA Cache + Manifests) & Add-On E4 (OST)")
    ap.add_argument(
        "--work-dir",
        type=Path,
        default=Path(os.environ.get("OB1_PHASE_B_DIR", "/tmp/ob1_phase_b_b0a")),
        help="Output working directory for msa_cache_195aa/, msa_cache_214aa/, manifests & E4.",
    )
    ap.add_argument(
        "--repo-root",
        type=Path,
        default=ROOT,
        help="Path to openbind-blind-challenge-1 repository root.",
    )
    ap.add_argument(
        "--raw-a3m",
        type=Path,
        nargs="*",
        default=None,
        help="Optional pre-downloaded 252-aa raw A3M file(s) (skips MMseqs2 API query).",
    )
    ap.add_argument("--mmseqs-url", type=str, default=DEFAULT_MMSEQS_URL)
    ap.add_argument("--max-paired-rows", type=int, default=2048)
    ap.add_argument("--protenix-seeds", type=int, nargs="+", default=[101, 202])
    ap.add_argument("--of3-seeds", type=int, nargs="+", default=[101])
    ap.add_argument(
        "--of3-precision",
        type=str,
        choices=("bf16-mixed", "32-true"),
        default="32-true",
        help="OpenFold3 PyTorch Lightning trainer precision written into runner.yml.",
    )
    ap.add_argument(
        "--run-e4-ost",
        action="store_true",
        help="Run Add-On E4 real OpenStructure `ost compare-ligand-structures` parity check.",
    )
    ap.add_argument("--ost-bin", type=str, default="ost")
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Offline dry-run using synthetic 252-aa A3M (skips MMseqs2 API & OST).",
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.perf_counter()
    rec_7h2o = args.repo_root / "data" / "holo_library" / "receptors_154" / "7H2O.pdb"
    verify_7h2o_sequences(rec_7h2o if rec_7h2o.exists() else None)
    args.work_dir.mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        print("[Colab B0-A] Running offline --dry-run with synthetic 252-aa A3M...")
        raw_texts = [build_synthetic_dryrun_a3m()]
    elif args.raw_a3m:
        print(f"[Colab B0-A] Reading {len(args.raw_a3m)} local raw A3M file(s)...")
        raw_texts = [p.read_text() for p in args.raw_a3m]
    else:
        print(
            f"[Colab B0-A] Querying ColabFold MMseqs2 API ({args.mmseqs_url}) for 252-aa query..."
        )
        a3m_paths = query_colabfold_mmseqs2(
            SEQ_CIS_252, args.work_dir / "mmseqs_raw", api_url=args.mmseqs_url
        )
        raw_texts = [p.read_text() for p in a3m_paths]

    msa_summary = compile_msa_caches(
        raw_texts,
        args.work_dir,
        max_paired_rows=args.max_paired_rows,
    )
    manifest_info = emit_cofold_manifests(
        args.work_dir,
        msa_summary,
        protenix_seeds=args.protenix_seeds,
        of3_seeds=args.of3_seeds,
        of3_precision=args.of3_precision,
    )

    e4_report: dict[str, Any] | None = None
    if args.run_e4_ost and not args.dry_run:
        print(
            "[Add-On E4] Running OpenStructure 2.12.0 "
            "`ost compare-ligand-structures` on 10 complexes..."
        )
        e4_report = run_addon_e4_ost_parity(
            args.work_dir, repo_root=args.repo_root, ost_bin=args.ost_bin
        )

    gate_report = assert_gate_b0a(args.work_dir, manifest_info, e4_report=e4_report)
    elapsed_s = round(time.perf_counter() - t0, 2)
    summary_out = {
        "protocol": "PLAN v3.1 Colab B0-A + Add-On E4",
        "dry_run": bool(args.dry_run),
        "elapsed_s": elapsed_s,
        "msa_summary": msa_summary,
        "manifests": {
            "n_protenix_jsons": manifest_info["n_protenix_jsons"],
            "n_of3_jsons": manifest_info["n_of3_jsons"],
            "of3_runner_yaml": manifest_info["of3_runner_yaml"],
        },
        "gate_b0a_checks": gate_report,
    }
    (args.work_dir / "gate_b0a_report.json").write_text(json.dumps(summary_out, indent=2) + "\n")
    print(f"[Colab B0-A] Completed in {elapsed_s:.2f}s -> {args.work_dir / 'gate_b0a_report.json'}")
    print("[ASSERT Gate B0-A] PASS:", json.dumps(gate_report))


if __name__ == "__main__":
    main()
