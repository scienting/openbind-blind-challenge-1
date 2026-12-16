# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Phase 0 crystallographic and chemical triage backed by provsnap lockfiles."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import gemmi
import numpy as np
import polars as pl
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator, rdFMCS
from rdkit.Chem.Scaffolds import MurckoScaffold

EXCLUDE_SOLVENTS_IONS: frozenset[str] = frozenset(
    {
        "HOH",
        "DOD",
        "SO4",
        "PO4",
        "ACT",
        "EDO",
        "GOL",
        "PEG",
        "PGE",
        "PG4",
        "1PE",
        "P6G",
        "DMS",
        "CL",
        "NA",
        "MG",
        "ZN",
        "CA",
        "K",
        "BR",
        "IOD",
        "FMT",
        "ACE",
        "NH4",
        "TRS",
        "MPD",
        "MES",
        "HEZ",
        "BO3",
        "CIT",
        "TAR",
        "SUL",
        "BME",
        "UNL",
        "UNX",
    }
)


def _load_structure(cif_path: Path) -> gemmi.Structure:
    st = gemmi.read_structure(str(cif_path))
    st.setup_entities()
    st.remove_alternative_conformations()
    return st


def _get_polymer_chains(model: gemmi.Model) -> tuple[gemmi.Chain | None, gemmi.Chain | None]:
    poly_chains: list[tuple[int, gemmi.Chain]] = []
    for ch in model:
        aa_count = sum(1 for r in ch if gemmi.find_tabulated_residue(r.name).is_amino_acid())
        if aa_count >= 25:
            poly_chains.append((aa_count, ch))
    poly_chains.sort(key=lambda item: item[0])
    if len(poly_chains) >= 2:
        return poly_chains[0][1], poly_chains[1][1]
    if len(poly_chains) == 1:
        return None, poly_chains[0][1]
    return None, None


def _murcko_smiles(mol: Chem.Mol) -> str:
    fn: Any = MurckoScaffold.MurckoScaffoldSmiles
    return str(fn(mol=mol))


def _count_defined_chiral_centers(mol: Chem.Mol) -> int:
    fn: Any = Chem.FindMolChiralCenters
    return len(fn(mol, includeUnassigned=False))


def _superpose_ns3_by_seq(
    ref_ns3: gemmi.Chain,
    mov_chain: gemmi.Chain,
    max_ref_resnum: int | None = None,
) -> tuple[gemmi.SupResult, dict[int, float]]:
    """Sequence-align mov_chain onto ref_ns3 (handles linked gZiPro like 9TPG)."""
    ref_poly = ref_ns3.get_polymer()
    mov_poly = mov_chain.get_polymer()
    ref_res = [r for r in ref_poly if gemmi.find_tabulated_residue(r.name).is_amino_acid()]
    mov_res = [r for r in mov_poly if gemmi.find_tabulated_residue(r.name).is_amino_acid()]
    ref_seq = gemmi.one_letter_code([r.name for r in ref_res])
    mov_seq = gemmi.one_letter_code([r.name for r in mov_res])
    aln = gemmi.align_string_sequences(list(ref_seq), list(mov_seq), [])
    aln_lines = aln.formatted(ref_seq, mov_seq).splitlines()
    f_ref, f_mov = aln_lines[0], aln_lines[2]
    pairs: list[tuple[gemmi.Residue, gemmi.Residue]] = []
    ri, mi = 0, 0
    for c_ref, c_mov in zip(f_ref, f_mov, strict=False):
        if c_ref != "-" and c_mov != "-":
            pairs.append((ref_res[ri], mov_res[mi]))
        if c_ref != "-":
            ri += 1
        if c_mov != "-":
            mi += 1

    ref_ca: list[gemmi.Position] = []
    mov_ca: list[gemmi.Position] = []
    for rr, mr in pairs:
        if "CA" not in rr or "CA" not in mr:
            continue
        if max_ref_resnum is not None and (rr.seqid.num is None or rr.seqid.num > max_ref_resnum):
            continue
        ref_ca.append(rr["CA"][0].pos)
        mov_ca.append(mr["CA"][0].pos)

    sup = gemmi.superpose_positions(ref_ca, mov_ca)
    shifts: dict[int, float] = {}
    for rr, mr in pairs:
        if "CA" in rr and "CA" in mr and rr.seqid.num is not None:
            moved_pos = gemmi.Position(sup.transform.apply(mr["CA"][0].pos))
            shifts[int(rr.seqid.num)] = round(rr["CA"][0].pos.dist(moved_pos), 3)
    return sup, shifts


def _superpose_ns3(
    ref_ns3: gemmi.Chain,
    mov_ns3: gemmi.Chain,
    max_seq_num: int | None = None,
) -> gemmi.SupResult:
    if max_seq_num is not None:
        sup, _ = _superpose_ns3_by_seq(ref_ns3, mov_ns3, max_ref_resnum=max_seq_num)
        return sup
    return gemmi.calculate_superposition(
        ref_ns3.get_polymer(),
        mov_ns3.get_polymer(),
        gemmi.PolymerType.PeptideL,
        gemmi.SupSelect.CaP,
    )


def _export_clean_complex(
    st: gemmi.Structure,
    out_pdb: Path,
    transform: gemmi.Transform | None = None,
    keep_waters_radius: float = 0.0,
) -> None:
    out = gemmi.Structure()
    out.name = st.name
    out.cell = st.cell
    out.spacegroup_hm = st.spacegroup_hm
    m_clone = st[0].clone()
    if transform is not None:
        m_clone.transform_pos_and_adp(transform)

    ns2b, ns3 = _get_polymer_chains(m_clone)
    m_out = gemmi.Model(1)

    if ns2b is not None:
        c_a = gemmi.Chain("A")
        for r in ns2b:
            if gemmi.find_tabulated_residue(r.name).is_amino_acid():
                c_a.add_residue(r.clone())
        m_out.add_chain(c_a)

    if ns3 is not None:
        c_b = gemmi.Chain("B")
        for r in ns3:
            if gemmi.find_tabulated_residue(r.name).is_amino_acid():
                c_b.add_residue(r.clone())
        m_out.add_chain(c_b)

    lig_atoms_pos: list[gemmi.Position] = []
    c_lig = gemmi.Chain("C")
    lig_idx = 1
    for ch in m_clone:
        for r in ch:
            info = gemmi.find_tabulated_residue(r.name)
            if not info.is_amino_acid() and r.name not in EXCLUDE_SOLVENTS_IONS and len(r) >= 6:
                rc = r.clone()
                rc.seqid = gemmi.SeqId(str(lig_idx))
                c_lig.add_residue(rc)
                lig_idx += 1
                for a in rc:
                    lig_atoms_pos.append(a.pos)
    if len(c_lig) > 0:
        m_out.add_chain(c_lig)

    if keep_waters_radius > 0.0:
        ref_centers = list(lig_atoms_pos)
        if not ref_centers and ns3 is not None:
            for r in ns3:
                if r.seqid.num in (51, 75, 129, 130, 135, 151, 161):
                    for a in r:
                        ref_centers.append(a.pos)
        c_w = gemmi.Chain("W")
        w_idx = 1
        for ch in m_clone:
            for r in ch:
                if r.name == "HOH":
                    for a in r:
                        if any(a.pos.dist(p) <= keep_waters_radius for p in ref_centers):
                            rw = r.clone()
                            rw.seqid = gemmi.SeqId(str(w_idx))
                            c_w.add_residue(rw)
                            w_idx += 1
                            break
        if len(c_w) > 0:
            m_out.add_chain(c_w)

    out.add_model(m_out)
    out.write_pdb(str(out_pdb))


def _extract_ccd_descriptors(ccd_cif: Path) -> tuple[str, str, str]:
    """Extract (canonical_smiles, inchi, inchikey) from a wwPDB CCD .cif file."""
    doc = gemmi.cif.read(str(ccd_cif))
    blk = doc.sole_block()
    smiles_canon_oe = ""
    smiles_canon_cactvs = ""
    smiles_fallback = ""
    inchi = ""
    inchikey = ""
    for row in blk.find("_pdbx_chem_comp_descriptor.", ["type", "program", "descriptor"]):
        dtype = gemmi.cif.as_string(row[0]).strip()
        prog = gemmi.cif.as_string(row[1]).strip()
        val = gemmi.cif.as_string(row[2]).strip()
        if dtype == "SMILES_CANONICAL" and "OpenEye" in prog:
            smiles_canon_oe = val
        elif dtype == "SMILES_CANONICAL" and "CACTVS" in prog:
            smiles_canon_cactvs = val
        elif dtype == "SMILES" and not smiles_fallback:
            smiles_fallback = val
        elif dtype == "InChI" and not inchi:
            inchi = val
        elif dtype == "InChIKey" and not inchikey:
            inchikey = val
    smiles = smiles_canon_oe or smiles_canon_cactvs or smiles_fallback
    return smiles, inchi, inchikey


def run_phase0_triage(
    lock_path: Path,
    raw_export_dir: Path,
    processed_dir: Path,
    structures_dir: Path | None = None,
    ccd_export_dir: Path = Path("data/raw/zikv_ccd"),
    verify_lock: bool = True,
) -> dict[str, Any]:
    """Verify provsnap lockfile, compute processed Parquet datasets, and export 3D scenes."""
    snapshot_id = "unverified"
    if verify_lock:
        import provsnap

        report = provsnap.verify(lock_path)
        if not report.ok:
            msg = f"provsnap verification failed for {lock_path}"
            raise RuntimeError(msg)
        snapshot_id = report.snapshot_id
    else:
        import json

        snapshot_id = str(json.loads(lock_path.read_text()).get("snapshot_id", "unknown"))

    processed_dir.mkdir(parents=True, exist_ok=True)
    if structures_dir is not None:
        structures_dir.mkdir(parents=True, exist_ok=True)

    # Read exported provsnap Parquet tables into Polars
    entries_df = pl.read_parquet(raw_export_dir / "rcsb.entries.parquet")
    ccd_files_df = pl.read_parquet(ccd_export_dir / "rcsb.files.parquet")
    files_dir = raw_export_dir / "files"
    blinded_csv = (
        files_dir
        / "huggingface"
        / "dataset"
        / "openadmet"
        / "openbind-blind-challenge-1"
        / "openbind-blind-challenge-1-TEST-BLINDED.csv"
    )

    # Load primary apo reference 29HN (and 8PN6) from provsnap-materialized .cif.gz files
    cif_29hn = files_dir / "pdb_000029hn.cif.gz"
    st_ref = _load_structure(cif_29hn)
    ref_ns2b, ref_ns3 = _get_polymer_chains(st_ref[0])
    if ref_ns2b is None or ref_ns3 is None:
        msg = "Failed to locate NS2B and NS3 polymer chains in 29HN"
        raise RuntimeError(msg)

    pocket_pts = [
        r["CA"][0].pos for r in ref_ns3 if r.seqid.num in (51, 129, 135, 151, 161) and "CA" in r
    ]
    pocket_center = gemmi.Position(
        sum(p.x for p in pocket_pts) / len(pocket_pts),
        sum(p.y for p in pocket_pts) / len(pocket_pts),
        sum(p.z for p in pocket_pts) / len(pocket_pts),
    )

    as_pts = [
        r["CA"][0].pos for r in ref_ns3 if r.seqid.num in (69, 83, 116, 123, 164) and "CA" in r
    ]
    as_center = gemmi.Position(
        sum(p.x for p in as_pts) / len(as_pts),
        sum(p.y for p in as_pts) / len(as_pts),
        sum(p.z for p in as_pts) / len(as_pts),
    )

    # 1. Reconstruct P4_322 symmetry neighborhood around apo 29HN
    ns = gemmi.NeighborSearch(st_ref[0], st_ref.cell, 12.0).populate(include_h=False)
    res_min_sym_dist: dict[tuple[str, int, str], float] = {}
    sym_ops_seen: set[tuple[int, int, int, int]] = set()

    for chain_tag, ch in (("NS2B", ref_ns2b), ("NS3", ref_ns3)):
        for r in ch:
            if not gemmi.find_tabulated_residue(r.name).is_amino_acid() or r.seqid.num is None:
                continue
            key = (chain_tag, int(r.seqid.num), r.name)
            for atom in r:
                for mark in ns.find_atoms(atom.pos, "\0", radius=12.0):
                    if mark.image_idx == 0:
                        nim = st_ref.cell.find_nearest_pbc_image(atom.pos, mark.pos, 0)
                        if nim.same_asu():
                            continue
                        sym_key = (0, *nim.pbc_shift)
                        d = nim.dist()
                    else:
                        target_pos = st_ref[0][mark.chain_idx][mark.residue_idx][mark.atom_idx].pos
                        nim = st_ref.cell.find_nearest_pbc_image(
                            atom.pos, target_pos, mark.image_idx
                        )
                        sym_key = (mark.image_idx, *nim.pbc_shift)
                        d = nim.dist()
                    if d < res_min_sym_dist.get(key, 99.0):
                        res_min_sym_dist[key] = d
                    if d <= 8.5:
                        sym_ops_seen.add(sym_key)

    # Compute closed (29HN) vs open (9TPG) Ca shift via sequence alignment (handles linked gZiPro)
    st_9tpg = _load_structure(files_dir / "pdb_00009tpg.cif.gz")
    _, ns3_9tpg = _get_polymer_chains(st_9tpg[0])
    ca_shift_map: dict[int, float] = {}
    sup_9tpg: gemmi.SupResult | None = None
    if ns3_9tpg is not None:
        sup_9tpg, ca_shift_map = _superpose_ns3_by_seq(ref_ns3, ns3_9tpg, max_ref_resnum=145)

    lattice_rows = [
        {
            "chain": ctag,
            "resnum": rnum,
            "resname": rname,
            "min_symmetry_dist_angstrom": round(d, 3),
            "open_9tpg_ca_shift_angstrom": ca_shift_map.get(rnum) if ctag == "NS3" else None,
        }
        for (ctag, rnum, rname), d in sorted(res_min_sym_dist.items())
    ]
    pl.DataFrame(lattice_rows).write_parquet(processed_dir / "ns3_lattice_and_open_shift.parquet")

    # Build symmetry-mate shell and clean Mol* scenes if structures_dir is requested
    sym_ca_slice: list[list[float]] = []
    images = list(st_ref.cell.images)
    ca_central = gemmi.Chain("A")
    for r in ref_ns2b:
        if gemmi.find_tabulated_residue(r.name).is_amino_acid():
            ca_central.add_residue(r.clone())
    cb_central = gemmi.Chain("B")
    for r in ref_ns3:
        if gemmi.find_tabulated_residue(r.name).is_amino_acid():
            cb_central.add_residue(r.clone())

    sym_st = gemmi.Structure()
    sym_st.name = "29HN_P4322_SHELL"
    sym_st.cell = st_ref.cell
    sym_st.spacegroup_hm = st_ref.spacegroup_hm
    sym_model = gemmi.Model(1)
    sym_model.add_chain(ca_central.clone())
    sym_model.add_chain(cb_central.clone())

    central_ca_positions = [
        cr["CA"][0].pos
        for cch in (ref_ns2b, ref_ns3)
        for cr in cch
        if gemmi.find_tabulated_residue(cr.name).is_amino_acid() and "CA" in cr
    ]
    chain_letters = "DEFGHIJKLMNPQRSTUVWXYZ"
    c_idx = 0
    for img_idx, sx, sy, sz in sorted(sym_ops_seen):
        if c_idx >= len(chain_letters):
            break
        sym_chain = gemmi.Chain(chain_letters[c_idx])
        added_res = 0
        for src_ch in (ref_ns2b, ref_ns3):
            for r in src_ch:
                if not gemmi.find_tabulated_residue(r.name).is_amino_acid() or "CA" not in r:
                    continue
                fpos = st_ref.cell.fractionalize(r["CA"][0].pos)
                if img_idx > 0:
                    fpos = images[img_idx - 1].apply(fpos)
                fpos.x += sx
                fpos.y += sy
                fpos.z += sz
                opos = st_ref.cell.orthogonalize(fpos)
                if min(opos.dist(cp) for cp in central_ca_positions) <= 11.5:
                    rc = r.clone()
                    for a in rc:
                        af = st_ref.cell.fractionalize(a.pos)
                        if img_idx > 0:
                            af = images[img_idx - 1].apply(af)
                        af.x += sx
                        af.y += sy
                        af.z += sz
                        a.pos = st_ref.cell.orthogonalize(af)
                    rc.seqid = gemmi.SeqId(str(added_res + 1))
                    sym_chain.add_residue(rc)
                    added_res += 1
                    if abs(opos.z - pocket_center.z) <= 14.0:
                        sym_ca_slice.append([round(opos.x, 2), round(opos.y, 2), round(opos.z, 2)])
        if added_res > 0:
            sym_model.add_chain(sym_chain)
            c_idx += 1
    sym_st.add_model(sym_model)

    if structures_dir is not None:
        _export_clean_complex(st_ref, structures_dir / "29hn_apo_clean.pdb", keep_waters_radius=6.5)
        cif_8pn6 = files_dir / "pdb_00008pn6.cif.gz"
        if cif_8pn6.exists():
            st_8pn6 = _load_structure(cif_8pn6)
            _, ns3_8pn6 = _get_polymer_chains(st_8pn6[0])
            if ns3_8pn6 is not None:
                sup_8pn6 = _superpose_ns3(ref_ns3, ns3_8pn6)
                _export_clean_complex(
                    st_8pn6,
                    structures_dir / "8pn6_apo_clean.pdb",
                    transform=sup_8pn6.transform,
                    keep_waters_radius=6.5,
                )
        sym_st.write_pdb(str(structures_dir / "29hn_p4322_symmetry_shell.pdb"))
        st_7i9o = _load_structure(files_dir / "pdb_00007i9o.cif.gz")
        _, ns3_7i9o = _get_polymer_chains(st_7i9o[0])
        if ns3_7i9o is not None:
            sup_7i9o = _superpose_ns3(ref_ns3, ns3_7i9o)
            _export_clean_complex(
                st_7i9o,
                structures_dir / "7i9o_soaked_holo.pdb",
                transform=sup_7i9o.transform,
                keep_waters_radius=4.5,
            )
        if sup_9tpg is not None:
            _export_clean_complex(
                st_9tpg,
                structures_dir / "9tpg_open_allosteric.pdb",
                transform=sup_9tpg.transform,
            )

    # 2. Scan ALL 237 provsnap-locked ZIKV structures to build catalog + P4_322 holo hotspots
    catalog_rows: list[dict[str, Any]] = []
    holo_ligand_rows: list[dict[str, Any]] = []
    residue_contact_counts: Counter[str] = Counter()
    p4322_holo_complexes = 0

    hotspot_st = gemmi.Structure()
    hotspot_st.name = "CZIPRO_P4322_HOTSPOTS"
    hm = gemmi.Model(1)
    hm.add_chain(ca_central.clone())
    hm.add_chain(cb_central.clone())
    h_lig_chain = gemmi.Chain("C")
    h_lig_seq = 1

    for row in entries_df.iter_rows(named=True):
        wwpdb_id = str(row["pdb_id"]).lower()
        pid = wwpdb_id[-4:].upper() if wwpdb_id.startswith("pdb_0000") else wwpdb_id.upper()
        pub_date = str(row["_public_on"])
        cif_file = files_dir / f"{wwpdb_id}.cif.gz"
        if not cif_file.exists():
            cif_file = files_dir / f"pdb_0000{pid.lower()}.cif.gz"
        if not cif_file.exists():
            continue
        st_i = _load_structure(cif_file)
        sg = st_i.spacegroup_hm or str(row.get("space_group") or "")
        _, ns3_i = _get_polymer_chains(st_i[0])
        rmsd_to_29hn: float | None = None
        sup_i: gemmi.SupResult | None = None
        if ns3_i is not None:
            sup_i = _superpose_ns3(ref_ns3, ns3_i)
            rmsd_to_29hn = round(float(sup_i.rmsd), 3)

        if pub_date < "2021-10-01":
            cutoff_era = "AF3 Window (<=2021-09-30)"
        elif pub_date < "2023-06-02":
            cutoff_era = "Boltz-2 Window (2021-10..2023-06)"
        else:
            cutoff_era = "Post-Boltz-2 (>2023-06-01)"

        methods = row.get("experimental_methods") or []
        primary_method = str(methods[0]) if methods else "UNKNOWN"

        catalog_rows.append(
            {
                "pdb_id": pid,
                "wwpdb_id": wwpdb_id,
                "public_on": pub_date,
                "cutoff_era": cutoff_era,
                "experimental_method": primary_method,
                "space_group": sg,
                "is_p4322": "P 43 2 2" in sg,
                "resolution_angstrom": row["resolution_angstrom"],
                "r_work": row.get("r_work"),
                "r_free": row.get("r_free"),
                "water_count": row.get("water_count"),
                "ns3_ca_rmsd_to_29hn": rmsd_to_29hn,
                "cell_a": round(st_i.cell.a, 2),
                "cell_c": round(st_i.cell.c, 2),
                "license": row["_license"],
            }
        )

        if "P 43 2 2" not in sg or pid in ("29HN", "8PN6") or sup_i is None or sup_i.rmsd > 1.5:
            continue

        mi = st_i[0].clone()
        mi.transform_pos_and_adp(sup_i.transform)
        found_lig = False
        contacted_here: set[str] = set()

        for ch in mi:
            for r in ch:
                info = gemmi.find_tabulated_residue(r.name)
                if info.is_amino_acid() or r.name in EXCLUDE_SOLVENTS_IONS or len(r) < 6:
                    continue
                atoms_pos = [a.pos for a in r if a.element.name != "H"]
                if len(atoms_pos) < 6:
                    continue
                cx = sum(p.x for p in atoms_pos) / len(atoms_pos)
                cy = sum(p.y for p in atoms_pos) / len(atoms_pos)
                cz = sum(p.z for p in atoms_pos) / len(atoms_pos)
                cpos = gemmi.Position(cx, cy, cz)
                d_ortho = cpos.dist(pocket_center)
                d_allo = cpos.dist(as_center)
                if min(d_ortho, d_allo) > 16.0:
                    continue
                site = (
                    "Box 1: Orthosteric (S1-S2)"
                    if d_ortho <= d_allo
                    else "Box 2: Allosteric (AS1'/AS2')"
                )
                holo_ligand_rows.append(
                    {
                        "pdb_id": pid,
                        "comp_id": r.name,
                        "heavy_atoms": len(atoms_pos),
                        "x": round(cx, 2),
                        "y": round(cy, 2),
                        "z": round(cz, 2),
                        "dist_orthosteric_angstrom": round(d_ortho, 2),
                        "dist_allosteric_angstrom": round(d_allo, 2),
                        "site": site,
                    }
                )
                found_lig = True
                # Keep all Box 2 allosteric poses + representative Box 1 poses in Mol* overlay
                if site.startswith("Box 2") or h_lig_seq <= 55:
                    rc = r.clone()
                    rc.seqid = gemmi.SeqId(str(h_lig_seq))
                    h_lig_chain.add_residue(rc)
                    h_lig_seq += 1

                for tag, ref_ch in (("NS2B", ref_ns2b), ("NS3", ref_ns3)):
                    for rr in ref_ch:
                        if not gemmi.find_tabulated_residue(rr.name).is_amino_acid():
                            continue
                        if any(
                            ra.pos.dist(lp) <= 4.0
                            for ra in rr
                            if ra.element.name != "H"
                            for lp in atoms_pos
                        ):
                            contacted_here.add(f"{tag}:{rr.name}{rr.seqid.num}")

        if found_lig:
            p4322_holo_complexes += 1
            for rk in contacted_here:
                residue_contact_counts[rk] += 1

    hm.add_chain(h_lig_chain)
    hotspot_st.add_model(hm)
    if structures_dir is not None:
        hotspot_st.write_pdb(str(structures_dir / "czipro_holo_hotspots.pdb"))

    pl.DataFrame(catalog_rows).write_parquet(processed_dir / "zikv_entries_catalog.parquet")
    pl.DataFrame(holo_ligand_rows).write_parquet(processed_dir / "p4322_holo_ligands.parquet")
    pl.DataFrame(
        [
            {
                "residue": res_key,
                "contact_complexes": cnt,
                "contact_pct": round(cnt / max(p4322_holo_complexes, 1) * 100.0, 2),
            }
            for res_key, cnt in residue_contact_counts.most_common()
        ]
    ).write_parquet(processed_dir / "p4322_residue_contacts.parquet")

    # 3. RDKit chemical space triage: 400 blinded SMILES vs provsnap-locked wwPDB CCD ligands
    mfpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    pub_mols: list[tuple[str, str, Chem.Mol]] = []
    pub_fps: list[Any] = []
    pub_scaffolds: set[str] = set()
    seen_comp: set[str] = set()
    ccd_dir = ccd_export_dir / "files" / "ccd"

    for frow in ccd_files_df.iter_rows(named=True):
        cid = str(frow["file_qualifier"] or "").upper()
        raw_pid = str(frow["pdb_id"] or "")
        pid = raw_pid[-4:].upper() if len(raw_pid) >= 4 else raw_pid.upper()
        if not cid or cid in EXCLUDE_SOLVENTS_IONS or cid in seen_comp:
            continue
        ccd_path = ccd_dir / f"{cid}.cif"
        if not ccd_path.exists():
            continue
        smi, _, _ = _extract_ccd_descriptors(ccd_path)
        if not smi:
            continue
        m = Chem.MolFromSmiles(smi)
        if m is not None and m.GetNumHeavyAtoms() >= 7:
            seen_comp.add(cid)
            pub_mols.append((cid, pid, m))
            pub_fps.append(mfpgen.GetFingerprint(m))
            scaf = _murcko_smiles(m)
            scaf_mol = Chem.MolFromSmiles(scaf) if scaf else None
            if scaf_mol is not None and scaf_mol.GetNumHeavyAtoms() >= 9:
                pub_scaffolds.add(scaf)

    blind_df = pl.read_csv(blinded_csv)
    triage_rows: list[dict[str, Any]] = []
    for brow in blind_df.iter_rows(named=True):
        mol_id = str(brow["Molecule_Name"])
        smi = str(brow["SMILES"])
        m = Chem.MolFromSmiles(smi)
        if m is None:
            msg = f"Invalid blinded SMILES for {mol_id}"
            raise RuntimeError(msg)
        ha = m.GetNumHeavyAtoms()
        n_chiral = _count_defined_chiral_centers(m)
        scaf = _murcko_smiles(m)

        fp = mfpgen.GetFingerprint(m)
        sims = DataStructs.BulkTanimotoSimilarity(fp, pub_fps)
        top_idx = np.argsort(sims)[::-1][:10]
        max_tanimoto = float(sims[int(top_idx[0])]) if len(top_idx) > 0 else 0.0

        best_mcs_atoms = 0
        best_mcs_cov = 0.0
        best_ref = ""
        for idx_val in top_idx:
            cid, pid, pm = pub_mols[int(idx_val)]
            mcs = rdFMCS.FindMCS(
                [m, pm],
                ringMatchesRingOnly=True,
                completeRingsOnly=True,
                bondCompare=rdFMCS.BondCompare.CompareOrderExact,
                timeout=1,
            )
            if mcs.numAtoms > 0:
                cov = mcs.numAtoms / ha
                if (mcs.numAtoms >= 10 and cov > best_mcs_cov) or (
                    best_mcs_atoms < 10 and cov > best_mcs_cov
                ):
                    best_mcs_cov = cov
                    best_mcs_atoms = mcs.numAtoms
                    best_ref = f"{pid}:{cid}"

        congeneric_anchor = (
            (best_mcs_atoms >= 10 and best_mcs_cov >= 0.60)
            or max_tanimoto >= 0.45
            or bool(scaf and scaf in pub_scaffolds)
        )
        if congeneric_anchor:
            tier = "Tier 1: Congeneric Series"
        elif ha >= 18:
            tier = "Tier 2: Moderate Analogues"
        else:
            tier = "Tier 3: Novel Fragments"

        triage_rows.append(
            {
                "molecule_name": mol_id,
                "smiles": smi,
                "heavy_atoms": ha,
                "chiral_centers": n_chiral,
                "is_chiral": n_chiral > 0,
                "murcko_scaffold": scaf,
                "max_tanimoto": round(max_tanimoto, 3),
                "mcs_atoms": best_mcs_atoms,
                "mcs_coverage": round(best_mcs_cov, 3),
                "best_public_anchor": best_ref,
                "tier": tier,
            }
        )

    triage_out_df = pl.DataFrame(triage_rows)
    triage_out_df.write_parquet(processed_dir / "blinded_ligand_triage.parquet")

    return {
        "snapshot_id": snapshot_id,
        "entries_total": len(catalog_rows),
        "p4322_holo_complexes": p4322_holo_complexes,
        "p4322_holo_ligands": len(holo_ligand_rows),
        "public_unique_ligands": len(pub_mols),
        "blind_ligands": len(triage_rows),
        "tier_counts": dict(Counter(r["tier"] for r in triage_rows)),
        "pocket_center": [
            round(pocket_center.x, 2),
            round(pocket_center.y, 2),
            round(pocket_center.z, 2),
        ],
        "sym_ca_slice_count": len(sym_ca_slice),
    }
