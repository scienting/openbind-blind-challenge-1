# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""S1-focused ligand featurization, holo catalog joining, and co-fold quadrant measurement."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import gemmi
import numpy as np
import polars as pl
from rdkit import Chem
from rdkit.Chem import Descriptors, rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

from scienting.openbind1.pocket_prior.types import (
    MORGAN_NBITS,
    MORGAN_RADIUS,
    QUADRANT_LABELS,
    TEMPORAL_CUTOFF_ISO,
    HoloTrainingExample,
    PocketPriorError,
    S1LigandDescriptor,
)
from scienting.openbind1.prep import protonate_ligand_ph48
from scienting.openbind1.scoring import _std_aa_name
from scienting.openbind1.structure_analysis.alignment import (
    ReferenceFrame7H2O,
    align_unit_to_7h2o,
    find_protease_units,
    select_best_altloc_heavy_atoms,
)
from scienting.openbind1.structure_analysis.geometry import (
    classify_quadrant,
    dihedral_deg,
)
from scienting.openbind1.structure_analysis.types import (
    CANONICAL_NS2B_RANGE,
    CANONICAL_NS3_RANGE,
)

# Localized S1-anchor SMARTS motifs capturing electrostatic/steric drivers of Tyr161/Asp129 shifts.
# Evaluated on the pH-4.8-standardized molecule so basic heterocycles (imidazoles, benzimidazoles,
# 2-/4-aminopyridines, quaternary aziniums) match [n;+1] without false-matching pyrrole/indole [nH].
_PAT_AMIDINE_GUANIDINE = Chem.MolFromSmarts("[#6;X3](=[#7;D1,D2])([#7;D1,D2])")
_PAT_ALIPH_CATION = Chem.MolFromSmarts("[#7;+1;X4;!a]")
_PAT_BASIC_HETEROCYCLE = Chem.MolFromSmarts("[n;+1]")
_PAT_ACIDIC = Chem.MolFromSmarts("[CX3](=O)[OX2H1,OX1-]")

_MORGAN_GEN: Any = rdFingerprintGenerator.GetMorganGenerator(
    radius=MORGAN_RADIUS, fpSize=MORGAN_NBITS
)


def featurize_s1_ligand(smiles: str) -> S1LigandDescriptor:
    """Compute pH-4.8-standardized S1 motif, steric-bulk, and ECFP4 descriptors for a ligand SMILES.

    All fingerprints, scaffolds, and steric/polar descriptors are computed on the canonical pH-4.8
    protomer from ``protonate_ligand_ph48`` so deprotonated query carboxylates and neutral holo
    carboxylic acids map to identical descriptors.

    Args:
        smiles: Input ligand SMILES string.

    Returns:
        Frozen ``S1LigandDescriptor``.

    Raises:
        PocketPriorError: If ``smiles`` cannot be parsed by RDKit.
    """
    mol_in = Chem.MolFromSmiles(smiles)
    if mol_in is None:
        msg = f"Invalid SMILES passed to featurize_s1_ligand: {smiles!r}"
        raise PocketPriorError(msg)

    mol_p48, q_ph48, smi_p48 = protonate_ligand_ph48(smiles)
    fp = _MORGAN_GEN.GetFingerprint(mol_p48)
    on_bits = frozenset(int(b) for b in fp.GetOnBits())

    scaf_fn: Any = MurckoScaffold.MurckoScaffoldSmiles
    scaf = str(scaf_fn(mol=mol_p48))
    asa_fn: Any = rdMolDescriptors.CalcLabuteASA
    tpsa_fn: Any = rdMolDescriptors.CalcTPSA
    fsp3_fn: Any = rdMolDescriptors.CalcFractionCSP3
    arom_fn: Any = rdMolDescriptors.CalcNumAromaticRings
    _ = Descriptors  # Ensures RDKit descriptor module registration.

    return S1LigandDescriptor(
        canonical_smiles=smi_p48,
        murcko_scaffold=scaf if scaf else smi_p48,
        formal_charge_ph48=int(q_ph48),
        heavy_atoms=int(mol_p48.GetNumHeavyAtoms()),
        aromatic_ring_count=int(arom_fn(mol_p48)),
        fsp3=float(fsp3_fn(mol_p48)),
        labute_asa=float(asa_fn(mol_p48)),
        tpsa=float(tpsa_fn(mol_p48)),
        has_amidine_guanidine=mol_p48.HasSubstructMatch(_PAT_AMIDINE_GUANIDINE),
        has_aliphatic_cation=mol_p48.HasSubstructMatch(_PAT_ALIPH_CATION),
        has_basic_heterocycle=mol_p48.HasSubstructMatch(_PAT_BASIC_HETEROCYCLE),
        has_acidic_group=mol_p48.HasSubstructMatch(_PAT_ACIDIC),
        ecfp4_on_bits=on_bits,
    )


def load_holo_training_examples(
    *,
    s1_holo_catalog_csv: Path,
    pocket_plasticity_parquet: Path,
    entries_catalog_parquet: Path | None = None,
    temporal_cutoff_iso: str = TEMPORAL_CUTOFF_ISO,
) -> list[HoloTrainingExample]:
    """Load strictly pre-cutoff closed ``P 4_3 2 2`` holo complexes with observed pocket states.

    Filters strictly to ``source_dataset == 'openbind1_inputs'``, ``is_p4322 == True``,
    ``is_closed_conformation == True``, non-null ``public_on <= temporal_cutoff_iso``
    (default ``'2025-06-30'``, excluding the 5 post-cutoff Batch-0 crystals ``9QS2``, ``9QSP``,
    ``9RM4``, ``9RM6``, ``9RM7``), and valid quadrant labels.
    """
    if not s1_holo_catalog_csv.is_file():
        msg = f"S1 holo catalog CSV not found: {s1_holo_catalog_csv}"
        raise PocketPriorError(msg)
    if not pocket_plasticity_parquet.is_file():
        msg = f"pocket_plasticity Parquet not found: {pocket_plasticity_parquet}"
        raise PocketPriorError(msg)

    entries_path = (
        entries_catalog_parquet
        if entries_catalog_parquet is not None
        else pocket_plasticity_parquet.parent / "zikv_entries_catalog.parquet"
    )
    if not entries_path.is_file():
        msg = (
            f"zikv_entries_catalog Parquet required for strict pre-cutoff filtering not found: "
            f"{entries_path}"
        )
        raise PocketPriorError(msg)

    cat_df = pl.read_csv(s1_holo_catalog_csv).filter(
        (pl.col("source_dataset") == "openbind1_inputs")
        & pl.col("canonical_smiles").is_not_null()
        & (pl.col("rdkit_sanitizable") == True)  # noqa: E712
    )
    pp_df = pl.read_parquet(pocket_plasticity_parquet).filter(
        (pl.col("source_dataset") == "openbind1_inputs")
        & (pl.col("unit_index") == 0)
        & pl.col("is_p4322")
        & pl.col("is_closed_conformation")
        & pl.col("tyr161_oh_shift_a").is_not_null()
        & pl.col("asp129_chi1_deg").is_not_null()
        & pl.col("quadrant").is_in(list(QUADRANT_LABELS))
    )
    dates_df = (
        pl.read_parquet(entries_path)
        .select(["pdb_id", pl.col("public_on").cast(pl.Utf8).alias("public_on")])
        .unique(subset=["pdb_id"], keep="first")
    )

    joined_all = (
        cat_df.join(
            pp_df.select(["pdb_id", "quadrant", "tyr161_oh_shift_a", "asp129_chi1_deg"]),
            on="pdb_id",
            how="inner",
        )
        .unique(subset=["entry_id"], keep="first")
        .join(dates_df, on="pdb_id", how="left")
    )
    missing_dates = joined_all.filter(pl.col("public_on").is_null())
    if missing_dates.height > 0:
        missing_ids = sorted(str(x) for x in missing_dates["pdb_id"].to_list())
        msg = (
            f"Missing public_on release dates in {entries_path} for holo PDB IDs: "
            f"{missing_ids[:10]}"
        )
        raise PocketPriorError(msg)

    joined = joined_all.filter(pl.col("public_on") <= temporal_cutoff_iso)

    examples: list[HoloTrainingExample] = []
    for row in joined.sort("entry_id").iter_rows(named=True):
        smi = str(row["canonical_smiles"]).strip()
        if not smi:
            continue
        desc = featurize_s1_ligand(smi)
        examples.append(
            HoloTrainingExample(
                entry_id=str(row["entry_id"]),
                pdb_id=str(row["pdb_id"]),
                comp_id=str(row["comp_id"]),
                quadrant=str(row["quadrant"]),
                tyr161_oh_shift_a=float(row["tyr161_oh_shift_a"]),
                asp129_chi1_deg=float(row["asp129_chi1_deg"]),
                descriptor=desc,
            )
        )
    if not examples:
        msg = (
            "Zero pre-cutoff closed P 4_3 2 2 holo training examples matched between catalog, "
            "plasticity, and temporal metadata"
        )
        raise PocketPriorError(msg)
    return examples


def _clone_with_std_aa_names(st: gemmi.Structure) -> gemmi.Structure:
    """Clone a structure and map Amber AA names (HID/HIE/HIP/CYX/ASH/GLH/LYN) to standard PDB."""
    st_norm = st.clone()
    for ch in st_norm[0]:
        for res in ch:
            std = _std_aa_name(res.name)
            if std != res.name:
                res.name = std
    return st_norm


def measure_receptor_quadrant(
    st: gemmi.Structure,
    ref: ReferenceFrame7H2O,
) -> tuple[str, float | None, float | None]:
    """Measure observed ``(quadrant, tyr161_oh_shift_a, asp129_chi1_deg)`` on a receptor structure.

    Uses the exact 195-CA 5.0 A outlier-trimmed Kabsch frame (``find_protease_units`` +
    ``align_unit_to_7h2o``) and Amber-safe AA normalization used to label
    ``data/processed/pocket_plasticity.parquet``, preventing B:Tyr161 displacement from being
    absorbed into a local pocket fit.
    """
    if len(st) == 0:
        msg = "Cannot measure receptor quadrant on empty gemmi.Structure"
        raise PocketPriorError(msg)

    st_norm = _clone_with_std_aa_names(st)
    units = find_protease_units(st_norm, ref)
    if not units:
        msg = "No canonical ZIKV NS2B-NS3 protease unit detected in receptor structure"
        raise PocketPriorError(msg)

    unit = units[0]
    _, rot, trans = align_unit_to_7h2o(
        pdb_id=st.name or "PRED",
        source_dataset="cofold_audit",
        unit_index=0,
        unit=unit,
        ref=ref,
    )

    a_start, _ = CANONICAL_NS2B_RANGE
    b_start, _ = CANONICAL_NS3_RANGE
    amap: dict[tuple[str, int], dict[str, np.ndarray]] = {}
    for ch_lbl, start, umap in (("A", a_start, unit["m_a"]), ("B", b_start, unit["m_b"])):
        for off, res in umap.items():
            key = (ch_lbl, start + off)
            amap[key] = {
                k: v[0] @ rot.T + trans for k, v in select_best_altloc_heavy_atoms(res).items()
            }

    tyr_shift: float | None = None
    tyr_atoms = amap.get(("B", 161))
    if tyr_atoms is not None and "OH" in tyr_atoms:
        tyr_shift = float(np.linalg.norm(tyr_atoms["OH"] - ref.tyr161_oh))

    asp_chi1: float | None = None
    asp_atoms = amap.get(("B", 129))
    if asp_atoms is not None and {"N", "CA", "CB", "CG"}.issubset(asp_atoms):
        asp_chi1 = float(
            dihedral_deg(
                asp_atoms["N"],
                asp_atoms["CA"],
                asp_atoms["CB"],
                asp_atoms["CG"],
            )
        )

    _, _, quad = classify_quadrant(tyr161_oh_shift_a=tyr_shift, asp129_chi1_deg=asp_chi1)
    return quad, tyr_shift, asp_chi1
