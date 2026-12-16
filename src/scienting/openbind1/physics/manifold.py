# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Closed holo crystallographic template manifold builder in the canonical 29HN frame."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import gemmi
import numpy as np
import polars as pl
from numpy.typing import NDArray
from rdkit import Chem

from scienting.openbind1.physics.manifold_io import (
    compute_xray_quality_weight,
    find_dimer_alignment_to_29hn,
    load_ref_29hn_ca_maps,
    reconstruct_ccd_ligand_3d,
    write_canonical_29hn_receptor,
)
from scienting.openbind1.physics.pocket_pca import measure_tyr161_rotamer
from scienting.openbind1.physics.types import (
    BOX1_CENTER_29HN_ANG,
    MIN_SYM_CLEARANCE_ANG,
    HoloTemplateRecord,
)

EXCLUDED_TIERS: frozenset[str] = frozenset(
    {"Excluded_LowDensity", "Excluded_Covalent", "Excluded_CrystalContact"}
)
TIER_DEDUP_RANK: dict[str, int] = {
    "Gold_P4322_Benchmark": 3,
    "Closed_Holo_HighRSCC": 2,
    "Silver_PanDDA_PartialOcc": 1,
}
MAX_POCKET_RADIUS_A: float = 12.0


def build_closed_holo_manifold(
    *,
    raw_openbind_dir: Path,
    raw_ccd_dir: Path,
    ref_29hn_cif: Path,
    ldq_parquet: Path,
    entries_parquet: Path,
    sym_wall_xyz: NDArray[np.float64],
    out_dir: Path,
) -> list[HoloTemplateRecord]:
    """Build ik14-deduplicated closed holo template manifold in the canonical 29HN frame."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ref_a, ref_b, rnums_a, rnums_b, seq_a, seq_b = load_ref_29hn_ca_maps(ref_29hn_cif)
    chem_any: Any = Chem

    ldq_df = pl.read_parquet(ldq_parquet)
    ent_df = pl.read_parquet(entries_parquet)
    ent_meta: dict[str, tuple[float, str]] = {
        str(r["pdb_id"]).upper(): (
            float(r["resolution_angstrom"]) if r["resolution_angstrom"] is not None else 2.5,
            str(r.get("space_group") or ""),
        )
        for r in ent_df.iter_rows(named=True)
    }

    best_by_ik14: dict[str, tuple[tuple[int, float, float], HoloTemplateRecord]] = {}
    box1_center = np.asarray(BOX1_CENTER_29HN_ANG, dtype=np.float64)

    for row in ldq_df.iter_rows(named=True):
        tier = str(row.get("benchmark_tier") or "")
        if tier in EXCLUDED_TIERS or tier.startswith("Excluded"):
            continue
        site_val = str(row.get("site") or "")
        if site_val.startswith("Box 2") or "Surface" in site_val or "Allosteric" in site_val:
            continue
        rscc_raw = row.get("rscc")
        if rscc_raw is None:
            continue
        rscc = float(rscc_raw)
        min_rscc = 0.60 if tier == "Silver_PanDDA_PartialOcc" else 0.70
        if rscc < min_rscc:
            continue

        pdb_id = str(row["pdb_id"]).upper()
        comp_id = str(row["comp_id"]).upper()
        auth_asym = str(row.get("auth_asym_id") or "").strip()
        auth_seq_raw = row.get("auth_seq_id")
        auth_seq_num: int | None = None
        if auth_seq_raw is not None and str(auth_seq_raw).strip().lstrip("-").isdigit():
            auth_seq_num = int(str(auth_seq_raw).strip())
        cif_path = raw_openbind_dir / f"pdb_0000{pdb_id.lower()}.cif.gz"
        ccd_path = raw_ccd_dir / f"{comp_id}.cif"
        if not ccd_path.is_file():
            ccd_path = raw_ccd_dir / "ccd" / f"{comp_id}.cif"
        if not cif_path.is_file() or not ccd_path.is_file():
            continue

        st = gemmi.read_structure(str(cif_path))
        st.setup_entities()
        st.remove_alternative_conformations()
        aligned = find_dimer_alignment_to_29hn(st, ref_a, ref_b, rnums_a, rnums_b, seq_a, seq_b)
        if aligned is None:
            continue
        map_a, map_b, rot, trans, _, _ = aligned

        lig_res: gemmi.Residue | None = None
        if auth_asym and auth_seq_num is not None:
            src_ch = st[0].find_chain(auth_asym)
            if src_ch is not None:
                for r in src_ch:
                    if (
                        r.name.strip().upper() == comp_id
                        and r.seqid.num is not None
                        and int(r.seqid.num) == auth_seq_num
                    ):
                        lig_res = r
                        break
        else:
            for ch in st[0]:
                for r in ch:
                    if r.name.strip().upper() == comp_id:
                        lig_res = r
                        break
                if lig_res is not None:
                    break
        if lig_res is None:
            continue

        rebuilt = reconstruct_ccd_ligand_3d(ccd_path, lig_res, rot, trans)
        if rebuilt is None:
            continue
        mol, smi = rebuilt
        conf = mol.GetConformer()
        pts = np.array(
            [
                [conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z]
                for i in range(mol.GetNumAtoms())
            ],
            dtype=np.float64,
        )
        if float(np.linalg.norm(np.mean(pts, axis=0) - box1_center)) > MAX_POCKET_RADIUS_A:
            continue
        if len(sym_wall_xyz) > 0:
            min_sw = float(
                np.min(np.linalg.norm(pts[:, None, :] - sym_wall_xyz[None, :, :], axis=2))
            )
            if min_sw < MIN_SYM_CLEARANCE_ANG:
                continue

        ik14 = str(chem_any.MolToInchiKey(mol))[:14]
        res_a, sg = ent_meta.get(pdb_id, (2.5, str(st.spacegroup_hm)))
        rank_key = (TIER_DEDUP_RANK.get(tier, 0), rscc, -res_a)
        if ik14 in best_by_ik14 and best_by_ik14[ik14][0] >= rank_key:
            continue

        tag = f"{pdb_id}_{comp_id}"
        rec_path = out_dir / f"{tag}_rec.pdb"
        sdf_path = out_dir / f"{tag}_lig.sdf"
        rec_st = write_canonical_29hn_receptor(pdb_id, map_a, map_b, rot, trans, rec_path)
        writer = Chem.SDWriter(str(sdf_path))
        mol.SetProp("_Name", tag)
        writer.write(mol)
        writer.close()
        _, _, tyr_cluster = measure_tyr161_rotamer(rec_st)
        w_xray = compute_xray_quality_weight(
            rscc=rscc,
            resolution_angstrom=res_a,
            benchmark_tier=tier,
            heavy_atoms=mol.GetNumHeavyAtoms(),
        )
        best_by_ik14[ik14] = (
            rank_key,
            HoloTemplateRecord(
                tag=tag,
                pdb_id=pdb_id,
                comp_id=comp_id,
                ik14=ik14,
                smiles=smi,
                heavy_atoms=int(mol.GetNumHeavyAtoms()),
                rscc=round(rscc, 4),
                resolution_angstrom=round(res_a, 3),
                benchmark_tier=tier,
                space_group=sg,
                tyr161_cluster=tyr_cluster,
                w_xray=w_xray,
                sdf_path=sdf_path,
                rec_pdb_path=rec_path,
            ),
        )

    records = sorted((v[1] for v in best_by_ik14.values()), key=lambda r: (-r.w_xray, r.tag))
    index_payload: list[dict[str, Any]] = [
        {
            "tag": r.tag,
            "pdb_id": r.pdb_id,
            "comp_id": r.comp_id,
            "ik14": r.ik14,
            "smiles": r.smiles,
            "heavy_atoms": r.heavy_atoms,
            "rscc": r.rscc,
            "resolution_angstrom": r.resolution_angstrom,
            "benchmark_tier": r.benchmark_tier,
            "space_group": r.space_group,
            "tyr161_cluster": r.tyr161_cluster,
            "w_xray": r.w_xray,
            "sdf_path": str(r.sdf_path),
            "rec_pdb_path": str(r.rec_pdb_path),
        }
        for r in records
    ]
    (out_dir / "holo_manifold_index.json").write_text(
        json.dumps(index_payload, indent=2) + "\n", encoding="utf-8"
    )
    return records
