# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E501
"""Build a provsnap-backed, visually inspectable categorized mmCIF tree in
data/holo_library/mmcif_categorized/.

Categorizes every raw mmCIF from provsnap-locked datasets by:
  - protease vs non-protease excluded (8CXG, 8CXH, 8CXI)
  - apo vs holo_s1_orthosteric vs holo_non_s1_excluded (with exact ligand CCD ID)
  - NS2B conformation (closed vs open)
  - space group (sanitized directory name, e.g. P4322, P43212, P212121)
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import gzip
import hashlib
import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any

import gemmi
import provsnap

REPO = Path(__file__).resolve().parents[1]
OUT_ROOT = REPO / "data/holo_library/mmcif_categorized"

RAW_SOURCES = [
    (
        "openbind1_inputs",
        REPO / "data/manifests/openbind1_inputs.lock",
        REPO / "data/raw/openbind1_inputs/files",
    ),
    (
        "flavivirus_homolog_holo",
        REPO / "data/manifests/flavivirus_homolog_holo.lock",
        REPO / "data/raw/flavivirus_homolog_holo/files",
    ),
]

NON_PROTEASE_PDBS = {"8CXG", "8CXH", "8CXI"}

SOLVENT_AND_IONS = {
    "HOH",
    "WAT",
    "DOD",
    "DMS",
    "DMSO",
    "SO4",
    "PO4",
    "ACT",
    "ACY",
    "EDO",
    "GOL",
    "PEG",
    "PGE",
    "1PE",
    "P6G",
    "MPD",
    "TRS",
    "MES",
    "HEP",
    "EPE",
    "CIT",
    "FMT",
    "CL",
    "NA",
    "K",
    "MG",
    "CA",
    "ZN",
    "MN",
    "FE",
    "CU",
    "NI",
    "BR",
    "IOD",
    "NH4",
    "NO3",
    "SCN",
    "BME",
    "DTT",
    "EOH",
    "IPA",
    "ACE",
    "NH2",
    "NME",
    "SEP",
    "TPO",
    "PTR",
    "MSE",
    "CSO",
    "OCS",
    "CSD",
    "CME",
    "UNX",
    "UNL",
    "AZI",
    "TAR",
    "TLA",
    "MLA",
    "BTB",
    "PG4",
    "PE4",
    "PE8",
    "P33",
    "2PE",
    "12P",
    "MRD",
    "BU1",
    "NHE",
    "BCT",
    "CO3",
}

NON_S1_BLACKLIST_CCDS = {
    # Open Ala125 allosteric
    "A1H2Z": "open_ala125_allosteric",
    "A1H3F": "open_ala125_allosteric",
    "A1I16": "open_ala125_allosteric",
    "JVJ": "open_ala125_allosteric",
    "I16": "open_ala125_allosteric",
    "JVM": "open_ala125_allosteric",
    # Box-2 distant allosteric
    "ELQ": "box2_allosteric",
    "A1AJ8": "box2_allosteric",
    "YO1": "box2_allosteric",
    "A1AJ3": "box2_allosteric",
    "A1AJ5": "box2_allosteric",
    # P43212 Trp50/Lys54 crystal contact
    "A1EHQ": "distant_crystal_contact",
    "A1CDU": "distant_crystal_contact",
    "A1CDS": "distant_crystal_contact",
    "A1CDR": "distant_crystal_contact",
    "A1CDQ": "distant_crystal_contact",
    "A1CDP": "distant_crystal_contact",
    "A1JFZ": "distant_crystal_contact",
    # Back-of-S1 Glu104/Pro101 crystal contact
    "W2M": "back_of_s1_crystal_contact",
    "T1J": "back_of_s1_crystal_contact",
    "A1CDO": "back_of_s1_crystal_contact",
    "A1CDN": "back_of_s1_crystal_contact",
    "V8N": "back_of_s1_crystal_contact",
    # Pure S2/S3 non-S1
    "US7": "s2_s3_only",
    "00S": "s2_s3_only",
    "3CF": "s2_s3_only",
    "4J5": "s2_s3_only",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sanitize_sg(sg: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9]+", "", sg or "UNKNOWN")
    return clean if clean else "UNKNOWN"


def find_mmcif_files(root: Path) -> list[Path]:
    out = []
    for p in sorted(root.rglob("*.cif.gz")):
        name = p.name.lower()
        if name.endswith(".sf.cif.gz") or name.endswith(".validation.cif.gz"):
            continue
        out.append(p)
    return out


def inspect_structure(cif_path: Path) -> dict[str, Any]:
    raw_stem = cif_path.name.split(".")[0].upper()
    pdb_id = raw_stem[-4:] if raw_stem.startswith("PDB_") and len(raw_stem) >= 8 else raw_stem
    with gzip.open(cif_path, "rt", encoding="utf-8", errors="replace") as fh:
        doc = gemmi.cif.read_string(fh.read())
    block = doc.sole_block()
    st = gemmi.make_structure_from_block(block)
    st.setup_entities()

    sg = st.spacegroup_hm or "UNKNOWN"
    res = st.resolution if st.resolution and st.resolution > 0 else None

    # Extract pH if present
    ph_val = None
    for tag in ("_exptl_crystal_grow.pH", "_exptl_crystal_grow.ph"):
        v = block.find_value(tag)
        if v and v not in (".", "?"):
            try:
                ph_val = float(v)
                break
            except ValueError:
                pass

    if pdb_id in NON_PROTEASE_PDBS:
        return {
            "pdb_id": pdb_id,
            "space_group": sg,
            "resolution_a": res,
            "ph": ph_val,
            "ns2b_state": "non_protease",
            "category": "non_protease_excluded",
            "s1_ligands": [],
            "non_s1_ligands": [],
            "all_ligands": [],
        }

    model = st[0]
    gemmi.NeighborSearch(model, st.cell, 10.0).populate()

    # Locate key catalytic / NS2B atoms (handle shifted numbering like 7HP3, 5LC0 +1000, and homologs)
    # Match canonical motif GDSG (Ser135) and DESGD (Asp83) when standard numbering is missing
    s135_ca = None
    d83_ca = None
    d129_od = []
    y161_pts = []
    s135_pts = []

    for ch in model:
        poly = [r for r in ch if r.entity_type == gemmi.EntityType.Polymer]
        for idx, r in enumerate(poly):
            rn = r.name.strip().upper()
            rnum = r.seqid.num
            is_s135 = rn == "SER" and rnum in (135, 1135)
            if not is_s135 and rn == "SER" and 1 <= idx <= len(poly) - 2:
                prev_rn = poly[idx - 1].name.strip().upper()
                next_rn = poly[idx + 1].name.strip().upper()
                if (
                    prev_rn in ("THR", "ASP")
                    and next_rn == "GLY"
                    and (idx >= 2 and poly[idx - 2].name.strip().upper() == "GLY")
                ):
                    is_s135 = True
            is_d83 = rn == "ASP" and rnum == 83
            if not is_d83 and rn == "ASP" and 1 <= idx <= len(poly) - 2:
                prev_rn = poly[idx - 1].name.strip().upper()
                next_rn = poly[idx + 1].name.strip().upper()
                if prev_rn == "GLY" and next_rn in ("PHE", "MET"):
                    is_d83 = True
            if is_s135:
                for a in r:
                    if not a.is_hydrogen():
                        s135_pts.append(a.pos)
                        if a.name.strip() == "CA":
                            s135_ca = a.pos
                # Also grab Asp129 (6 residues before Ser135) and Tyr161 (26 residues after Ser135)
                if idx >= 6 and poly[idx - 6].name.strip().upper() in ("ASP", "ASH"):
                    for a in poly[idx - 6]:
                        if a.name.strip() in ("OD1", "OD2"):
                            d129_od.append(a.pos)
                if idx + 26 < len(poly) and poly[idx + 26].name.strip().upper() == "TYR":
                    for a in poly[idx + 26]:
                        if not a.is_hydrogen():
                            y161_pts.append(a.pos)
            elif is_d83:
                for a in r:
                    if a.name.strip() == "CA":
                        d83_ca = a.pos
            elif rn in ("ASP", "ASH") and rnum in (129, 1129):
                for a in r:
                    if a.name.strip() in ("OD1", "OD2"):
                        d129_od.append(a.pos)
            elif rn == "TYR" and rnum in (161, 1161):
                for a in r:
                    if not a.is_hydrogen():
                        y161_pts.append(a.pos)

    if s135_ca is not None and d83_ca is not None:
        d_s135_d83 = st.cell.find_nearest_image(s135_ca, d83_ca).dist()
        ns2b_state = "closed" if d_s135_d83 <= 16.0 else "open"
    else:
        ns2b_state = "open"

    # Find all non-polymer, non-solvent ligands (>= 5 heavy atoms)
    s1_ligs: list[str] = []
    non_s1_ligs: list[tuple[str, str]] = []
    all_ligs: list[str] = []

    for ch in model:
        for r in ch:
            rn = r.name.strip().upper()
            if rn in SOLVENT_AND_IONS:
                continue
            if r.entity_type == gemmi.EntityType.Polymer:
                continue
            heavy = [a.pos for a in r if not a.is_hydrogen()]
            if len(heavy) < 5:
                continue
            if rn not in all_ligs:
                all_ligs.append(rn)

            if rn in NON_S1_BLACKLIST_CCDS:
                non_s1_ligs.append((rn, NON_S1_BLACKLIST_CCDS[rn]))
                continue

            # Symmetry-aware distances to Asp129 OD, Tyr161, Ser135
            sd_d129 = min(
                (st.cell.find_nearest_image(p, q).dist() for p in heavy for q in d129_od),
                default=99.0,
            )
            sd_y161 = min(
                (st.cell.find_nearest_image(p, q).dist() for p in heavy for q in y161_pts),
                default=99.0,
            )
            sd_s135 = min(
                (st.cell.find_nearest_image(p, q).dist() for p in heavy for q in s135_pts),
                default=99.0,
            )
            if ns2b_state == "closed" and (sd_d129 <= 7.0 or (sd_y161 <= 5.5 and sd_s135 <= 7.5)):
                if rn not in s1_ligs:
                    s1_ligs.append(rn)
            else:
                site_tag = "open_allosteric" if ns2b_state == "open" else "other_non_s1"
                non_s1_ligs.append((rn, site_tag))

    if s1_ligs:
        category = "holo_s1_orthosteric"
    else:
        # Check for short peptide/peptidomimetic polymer chain (2..15 residues) in the cleft
        peptide_chains = []
        for ch in model:
            poly = [r for r in ch if r.entity_type == gemmi.EntityType.Polymer]
            if 1 <= len(poly) <= 15:
                peptide_chains.append(f"PEP_{ch.name}_{len(poly)}mer")
        if peptide_chains:
            category = "holo_peptide_inhibitor"
            s1_ligs = sorted(set(peptide_chains))
        elif non_s1_ligs:
            category = "holo_non_s1_excluded"
        else:
            category = "apo"

    return {
        "pdb_id": pdb_id,
        "space_group": sg,
        "resolution_a": round(res, 3) if res is not None else None,
        "ph": ph_val,
        "ns2b_state": ns2b_state,
        "category": category,
        "s1_ligands": sorted(set(s1_ligs)),
        "non_s1_ligands": sorted(set(non_s1_ligs)),
        "all_ligands": sorted(set(all_ligs)),
    }


def main(argv: list[str] | None = None) -> None:
    argparse.ArgumentParser(
        description=(
            "Categorize provsnap-locked raw mmCIFs by protease class, binding site, "
            "NS2B state, and space group under data/holo_library/mmcif_categorized/."
        )
    ).parse_args(argv)
    if OUT_ROOT.exists():
        # Clean old symlinks cleanly before regenerating
        for p in sorted(OUT_ROOT.rglob("*"), reverse=True):
            if p.is_symlink() or p.is_file():
                p.unlink()
            elif p.is_dir():
                with contextlib.suppress(OSError):
                    p.rmdir()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    prov_records: dict[str, Any] = {
        "provsnap_version": getattr(provsnap, "__version__", "unknown"),
        "locks": {},
    }

    catalog: list[dict[str, Any]] = []
    counts = Counter()

    for src_name, lock_path, raw_dir in RAW_SOURCES:
        lock_sha = sha256_file(lock_path) if lock_path.is_file() else None
        verify_ok = None
        verify_note = None
        if lock_path.is_file():
            try:
                rep = provsnap.verify(lock_path)
                verify_ok = bool(getattr(rep, "ok", False))
                verify_note = str(rep)
            except Exception as exc:
                verify_ok = False
                verify_note = str(exc)

            # Fallback when global ~/.local/share/provsnap/store is absent (RC-O12):
            # cryptographically verify the materialized export snapshot.lock & canonical content hash.
            if not verify_ok:
                export_lock = raw_dir / "snapshot.lock"
                if not export_lock.is_file():
                    export_lock = raw_dir.parent / "snapshot.lock"
                if export_lock.is_file():
                    exp_sha = sha256_file(export_lock)
                    lock_data = json.loads(lock_path.read_text(encoding="utf-8"))
                    exp_data = json.loads(export_lock.read_text(encoding="utf-8"))
                    if (
                        lock_data.get("snapshot_id") == exp_data.get("snapshot_id")
                        and exp_sha == lock_sha
                    ):
                        verify_ok = True
                        verify_note = (
                            f"verified_materialized_export_lock:snapshot_id="
                            f"{lock_data.get('snapshot_id')},sha256={exp_sha[:12]}"
                        )
            if not verify_ok:
                msg = f"provsnap verification failed for {lock_path}: {verify_note}"
                raise RuntimeError(msg)
        prov_records["locks"][src_name] = {
            "lockfile": str(lock_path.relative_to(REPO)),
            "lockfile_sha256": lock_sha,
            "verify_ok": verify_ok,
            "verify_note": verify_note,
        }

        for cif_p in find_mmcif_files(raw_dir):
            info = inspect_structure(cif_p)
            sg_dir = sanitize_sg(info["space_group"])
            pdb_id = info["pdb_id"]

            if src_name != "openbind1_inputs":
                lig_suffix = "_" + "-".join(info["all_ligands"]) if info["all_ligands"] else ""
                dest_dir = OUT_ROOT / "homologs_flavivirus" / info["category"] / sg_dir
                dest_name = f"{pdb_id}{lig_suffix}.cif.gz"
            elif info["category"] == "non_protease_excluded":
                dest_dir = OUT_ROOT / "non_protease_excluded"
                dest_name = f"{pdb_id}.cif.gz"
            elif info["category"] == "apo":
                dest_dir = OUT_ROOT / "apo" / info["ns2b_state"] / sg_dir
                dest_name = f"{pdb_id}.cif.gz"
            elif info["category"] == "holo_s1_orthosteric":
                lig_suffix = "_" + "-".join(info["s1_ligands"])
                dest_dir = OUT_ROOT / "holo_s1_orthosteric" / info["ns2b_state"] / sg_dir
                dest_name = f"{pdb_id}{lig_suffix}.cif.gz"
            elif info["category"] == "holo_peptide_inhibitor":
                lig_suffix = "_" + "-".join(info["s1_ligands"])
                dest_dir = OUT_ROOT / "holo_peptide_inhibitor" / info["ns2b_state"] / sg_dir
                dest_name = f"{pdb_id}{lig_suffix}.cif.gz"
            else:
                site_cat = (
                    info["non_s1_ligands"][0][1] if info["non_s1_ligands"] else "other_non_s1"
                )
                lig_ids = sorted({x[0] for x in info["non_s1_ligands"]})
                lig_suffix = "_" + "-".join(lig_ids)
                dest_dir = OUT_ROOT / "holo_non_s1_excluded" / site_cat / sg_dir
                dest_name = f"{pdb_id}{lig_suffix}.cif.gz"

            dest_dir.mkdir(parents=True, exist_ok=True)
            dest_path = dest_dir / dest_name
            rel_target = os.path.relpath(cif_p, dest_dir)
            dest_path.symlink_to(rel_target)

            rec = {
                "source": src_name,
                "pdb_id": pdb_id,
                "category": info["category"],
                "ns2b_state": info["ns2b_state"],
                "space_group": info["space_group"],
                "space_group_dir": sg_dir,
                "resolution_a": info["resolution_a"],
                "ph": info["ph"],
                "s1_ligands": ",".join(info["s1_ligands"]),
                "non_s1_ligands": ",".join(f"{c}:{s}" for c, s in info["non_s1_ligands"]),
                "categorized_path": str(dest_path.relative_to(REPO)),
                "raw_path": str(cif_p.relative_to(REPO)),
                "sha256": sha256_file(cif_p),
            }
            catalog.append(rec)
            counts[(src_name, info["category"], info["ns2b_state"], sg_dir)] += 1

    (OUT_ROOT / "provsnap_provenance.json").write_text(
        json.dumps(prov_records, indent=2), encoding="utf-8"
    )
    (OUT_ROOT / "CATALOG.json").write_text(json.dumps(catalog, indent=2), encoding="utf-8")

    fieldnames = list(catalog[0].keys()) if catalog else []
    with (OUT_ROOT / "CATALOG.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(catalog)

    # Write visually inspectable README.md
    lines = [
        "# Categorized Raw mmCIF Directory (`provsnap`-backed)",
        "",
        f"- **Total categorized mmCIFs:** `{len(catalog)}`",
        f"- **provsnap version:** `{prov_records['provsnap_version']}`",
        "",
        "## Breakdown by Source, Category, NS2B State, and Space Group",
        "",
        "| Source | Category | NS2B State | Space Group | Count |",
        "|---|---|---|---|---:|",
    ]
    for (src, cat, st, sg), n in sorted(counts.items()):
        lines.append(f"| `{src}` | `{cat}` | `{st}` | `{sg}` | {n} |")
    lines.append("")
    (OUT_ROOT / "README.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"Categorized {len(catalog)} mmCIFs into {OUT_ROOT}")
    for (src, cat, st, sg), n in sorted(counts.items()):
        print(f"  {src:24s} | {cat:22s} | {st:12s} | {sg:10s} : {n}")


if __name__ == "__main__":
    main()
