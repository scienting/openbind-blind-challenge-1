# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Native-frame 3D interaction and pharmacophore recovery audit (S5 and S10 vs. crystals)."""

from __future__ import annotations

import dataclasses
import zipfile
from collections.abc import Iterable, Mapping
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import gemmi
import numpy as np
import polars as pl
from numpy.typing import NDArray
from rdkit import RDLogger

from scienting.openbind1 import scoring
from scienting.openbind1.postmortem.chem_utils import (
    dominant_ligand_altloc,
    select_orthosteric_unit,
)
from scienting.openbind1.postmortem.interactions_summary import summarize_interaction_recovery
from scienting.openbind1.postmortem.interactions_typing import (
    AtomPharmType,
    type_ligand_atoms,
    type_protein_atom,
)
from scienting.openbind1.postmortem.types import PostmortemError
from scienting.openbind1.structure_analysis import alignment as sa_align
from scienting.openbind1.structure_analysis import geometry as sa_geom
from scienting.openbind1.structure_analysis import interaction_geometry as sa_ig
from scienting.openbind1.structure_analysis import types as sa_types

FloatArray = NDArray[np.float64]
ResKey = tuple[str, int]
TypedKey = tuple[str, str, int]

_PROTEIN_RING_SPECS: dict[str, tuple[tuple[str, ...], ...]] = {
    "PHE": (("CG", "CD1", "CD2", "CE1", "CE2", "CZ"),),
    "TYR": (("CG", "CD1", "CD2", "CE1", "CE2", "CZ"),),
    "HIS": (("CG", "ND1", "CD2", "CE1", "NE2"),),
    "TRP": (("CG", "CD1", "NE1", "CE2", "CD2"), ("CD2", "CE2", "CE3", "CZ2", "CZ3", "CH2")),
}
_PAIR_CUTOFF_A: float = max(
    sa_types.HBOND_MAX_DIST_A,
    sa_types.HYDROPHOBIC_MAX_DIST_A,
    sa_types.SALT_BRIDGE_MAX_DIST_A,
    max(sa_types.BONDI_VDW_RADII_A[x] for x in sa_types.HALOGEN_DONOR_ELEMENTS)
    + max(sa_types.BONDI_VDW_RADII_A[y] for y in sa_types.HALOGEN_ACCEPTOR_ELEMENTS),
)
_WORKER_REF_7H2O: sa_align.ReferenceFrame7H2O | None = None


@dataclasses.dataclass(frozen=True, slots=True)
class ComplexInteractionProfile:
    """Native-frame residue-level interaction sets and buried SASA for one complex."""

    contacts_4a: frozenset[ResKey]
    hbonds: frozenset[ResKey]
    hydrophobic: frozenset[ResKey]
    salt_bridges: frozenset[ResKey]
    halogen_bonds: frozenset[ResKey]
    pi_stacks: frozenset[ResKey]
    buried_sasa_a2: float
    buried_frac: float

    @property
    def typed_plif(self) -> frozenset[TypedKey]:
        """Return tagged ``(interaction_type, chain, resnum)`` interaction set."""
        return frozenset(
            (kind, ch, rn)
            for kind, rset in (
                ("hbond", self.hbonds),
                ("hydrophobic", self.hydrophobic),
                ("salt_bridge", self.salt_bridges),
                ("halogen_bond", self.halogen_bonds),
                ("pi_stack", self.pi_stacks),
            )
            for ch, rn in rset
        )

    def pharm_flags(self) -> dict[str, bool]:
        """Return key ZIKV orthosteric pharmacophore presence booleans."""
        return {
            "asp129_salt_bridge": ("B", 129) in self.salt_bridges,
            "asp129_hbond": ("B", 129) in self.hbonds,
            "tyr161_pi_stack": ("B", 161) in self.pi_stacks,
            "tyr161_hbond": ("B", 161) in self.hbonds,
            "his51_pi_stack": ("B", 51) in self.pi_stacks,
            "his51_hbond": ("B", 51) in self.hbonds,
            "oxyanion_hbond": bool(self.hbonds & sa_types.OXYANION_HOLE_RESIDUES),
            "ns2b_salt_bridge": bool(self.salt_bridges & sa_types.NS2B_COFACTOR_POCKET_RESIDUES),
            "ns2b_hbond": bool(self.hbonds & sa_types.NS2B_COFACTOR_POCKET_RESIDUES),
        }


def _select_orthosteric_lig(model: gemmi.Model) -> gemmi.Residue:
    """Select the orthosteric ``LIG`` closest to the NS3 S1 quartet (matching ``scoring.py``)."""
    candidates = [res for ch in model for res in ch if res.name.upper() == "LIG"]
    if not candidates:
        raise PostmortemError("Missing or empty LIG residue for interaction recovery profiling")
    if len(candidates) == 1:
        return candidates[0]
    s1_pts = scoring._all_ns3_s1_quartet_coords(model)
    if len(s1_pts) > 0:
        return min(candidates, key=lambda r: scoring._chain_min_dist_to_points([r], s1_pts))
    return candidates[0]


def _extract_protein_frame(
    unit: Mapping[str, Any],
    *,
    preferred_altloc: str | None = None,
) -> tuple[
    FloatArray,
    FloatArray,
    list[tuple[str, int, str, str, str, AtomPharmType]],
    list[tuple[ResKey, FloatArray, FloatArray]],
]:
    """Collect canonical heavy-atom coords, vdW radii, chemical types, and aromatic rings."""
    p_coords: list[FloatArray] = []
    p_radii: list[float] = []
    p_meta: list[tuple[str, int, str, str, str, AtomPharmType]] = []
    p_rings: list[tuple[ResKey, FloatArray, FloatArray]] = []
    for ch_lbl, offset, umap in (
        ("A", sa_types.CANONICAL_NS2B_RANGE[0], unit["m_a"]),
        ("B", sa_types.CANONICAL_NS3_RANGE[0], unit["m_b"]),
    ):
        for idx, res in umap.items():
            rnum, rname = idx + offset, res.name.upper()
            amap = sa_align.select_best_altloc_heavy_atoms(res, preferred_altloc=preferred_altloc)
            for aname, (xyz, elem, _, _) in amap.items():
                p_coords.append(xyz)
                p_radii.append(sa_geom.vdw_radius_for_element(elem))
                p_meta.append(
                    (ch_lbl, rnum, rname, aname, elem, type_protein_atom(rname, aname, elem))
                )
            for atom_names in _PROTEIN_RING_SPECS.get(rname, ()):
                if all(an in amap for an in atom_names):
                    pts = np.array([amap[an][0] for an in atom_names], dtype=np.float64)
                    if (fitted := sa_ig.ring_centroid_and_normal(pts)) is not None:
                        p_rings.append(((ch_lbl, rnum), fitted[0], fitted[1]))
    return (
        np.array(p_coords, dtype=np.float64),
        np.array(p_radii, dtype=np.float64),
        p_meta,
        p_rings,
    )


def extract_complex_interactions(
    st_raw: gemmi.Structure,
    ref_7h2o: sa_align.ReferenceFrame7H2O,
    *,
    smiles: str | None = None,
) -> ComplexInteractionProfile:
    """Extract chemically typed canonical 3D interactions and buried SASA in the native frame."""
    st = st_raw.clone()
    for ch in st[0]:
        for res in ch:
            if (std := scoring._std_aa_name(res.name)) != res.name:
                res.name = std
    lig_res = _select_orthosteric_lig(st[0])
    lig_alt = dominant_ligand_altloc(lig_res)
    if not (lig_amap := sa_align.select_best_altloc_heavy_atoms(lig_res, preferred_altloc=lig_alt)):
        raise PostmortemError("Missing or empty LIG residue for interaction recovery profiling")
    l_names = list(lig_amap)
    l_xyz = np.array([lig_amap[n][0] for n in l_names], dtype=np.float64)
    l_elems = [lig_amap[n][1] for n in l_names]
    l_types = type_ligand_atoms(lig_amap, smiles=smiles)
    l_rad = np.array([sa_geom.vdw_radius_for_element(e) for e in l_elems], dtype=np.float64)
    units = sa_align.find_protease_units(st, ref_7h2o)
    if not units:
        raise PostmortemError("No canonical ZIKV protease unit detected for interaction profiling")
    unit = select_orthosteric_unit(units, l_xyz)
    p_xyz, p_rad, p_meta, p_rings = _extract_protein_frame(unit, preferred_altloc=lig_alt)
    dmat = np.linalg.norm(l_xyz[:, None, :] - p_xyz[None, :, :], axis=2)
    sasa_free = float(np.sum(sa_geom.compute_shrake_rupley_sasa(l_xyz, l_rad)))
    sasa_bound = float(
        np.sum(
            sa_geom.compute_shrake_rupley_sasa(
                np.vstack([l_xyz, p_xyz]),
                np.concatenate([l_rad, p_rad]),
                subset_indices=np.arange(l_xyz.shape[0], dtype=np.intp),
            )
        )
    )
    delta_sasa = max(0.0, sasa_free - sasa_bound)
    c4a, hb, hyd, sb, xb = (set[ResKey]() for _ in range(5))
    lig_dmat = np.linalg.norm(l_xyz[:, None, :] - l_xyz[None, :, :], axis=2)
    for li, (lelem, ltype) in enumerate(zip(l_elems, l_types, strict=True)):
        c_nbr: FloatArray | None = None
        if lelem in sa_types.HALOGEN_DONOR_ELEMENTS and l_xyz.shape[0] > 1:
            row_d = lig_dmat[li].copy()
            row_d[li] = float("inf")
            nbr_i = int(np.argmin(row_d))
            d_nbr = float(row_d[nbr_i])
            if (
                l_elems[nbr_i] == "C"
                and sa_types.HALOGEN_MIN_COVALENT_BOND_A
                <= d_nbr
                <= sa_types.HALOGEN_MAX_COVALENT_BOND_A
            ):
                c_nbr = l_xyz[nbr_i]
        for pi in np.flatnonzero(dmat[li] <= _PAIR_CUTOFF_A):
            dist = float(dmat[li, pi])
            pch, prnum, prname, paname, pelem, ptype = p_meta[int(pi)]
            rkey = (pch, prnum)
            if dist <= sa_types.HYDROPHOBIC_MAX_DIST_A:
                c4a.add(rkey)
            is_sb = (ltype.cationic and ptype.anionic) or (ltype.anionic and ptype.cationic)
            if dist <= sa_types.SALT_BRIDGE_MAX_DIST_A and is_sb:
                sb.add(rkey)
            if (
                dist <= sa_types.HBOND_MAX_DIST_A
                and not is_sb
                and ((ltype.hbd and ptype.hba) or (ltype.hba and ptype.hbd))
            ):
                hb.add(rkey)
            if dist <= sa_types.HYDROPHOBIC_MAX_DIST_A and ltype.hydrophobic and ptype.hydrophobic:
                hyd.add(rkey)
            if (
                pelem in sa_types.HALOGEN_ACCEPTOR_ELEMENTS
                and paname != "N"
                and (prname, paname) not in sa_types.HALOGEN_NON_ACCEPTOR_PROTEIN_ATOMS
                and sa_ig.is_auffinger_halogen_bond(c_nbr, l_xyz[li], lelem, p_xyz[int(pi)], pelem)
            ):
                xb.add(rkey)
    pi_s = {
        rk
        for lc, ln in sa_ig.detect_planar_aromatic_rings(lig_amap)
        for rk, pc, pn in p_rings
        if sa_ig.is_plip_pi_stack(lc, ln, pc, pn)
    }
    return ComplexInteractionProfile(
        contacts_4a=frozenset(c4a),
        hbonds=frozenset(hb),
        hydrophobic=frozenset(hyd),
        salt_bridges=frozenset(sb),
        halogen_bonds=frozenset(xb),
        pi_stacks=frozenset(pi_s),
        buried_sasa_a2=round(delta_sasa, 3),
        buried_frac=round((delta_sasa / sasa_free) if sasa_free > 0.0 else 0.0, 5),
    )


def set_prf_counts(
    ref: frozenset[Any], pred: frozenset[Any]
) -> tuple[int, int, int, float | None, float | None, float | None, float | None]:
    """Return ``(tp, fp, fn, precision, recall, f1, jaccard)`` with ``None`` on 0/0."""
    tp, fp, fn = len(ref & pred), len(pred - ref), len(ref - pred)
    prec = (tp / float(tp + fp)) if (tp + fp) > 0 else None
    rec = (tp / float(tp + fn)) if (tp + fn) > 0 else None
    f1 = (2.0 * tp / float(2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else None
    jacc = (tp / float(tp + fp + fn)) if (tp + fp + fn) > 0 else None
    return tp, fp, fn, prec, rec, f1, jacc


def _profile_sets(prof: ComplexInteractionProfile) -> dict[str, frozenset[Any]]:
    """Return named interaction sets for uniform comparison."""
    return {
        "contacts_4a": prof.contacts_4a,
        "typed_plif": prof.typed_plif,
        "hbond": prof.hbonds,
        "hydrophobic": prof.hydrophobic,
        "salt_bridge": prof.salt_bridges,
        "halogen_bond": prof.halogen_bonds,
        "pi_stack": prof.pi_stacks,
    }


def _interaction_worker(task: tuple[str, str | None, str, str, str]) -> dict[str, Any]:
    """Profile crystal, S5, and S10 native interactions for one target."""
    if _WORKER_REF_7H2O is None:
        raise PostmortemError("Interaction worker invoked before 7H2O reference initialization")
    tid, smiles, ref_txt, s5_txt, s10_txt = task
    exp_p = extract_complex_interactions(
        gemmi.read_pdb_string(ref_txt), _WORKER_REF_7H2O, smiles=smiles
    )
    s5_p = extract_complex_interactions(
        gemmi.read_pdb_string(s5_txt), _WORKER_REF_7H2O, smiles=smiles
    )
    s10_p = extract_complex_interactions(
        gemmi.read_pdb_string(s10_txt), _WORKER_REF_7H2O, smiles=smiles
    )
    exp_sets = _profile_sets(exp_p)
    row: dict[str, Any] = {
        "target_id": tid,
        **{f"exp_n_{k}": len(v) for k, v in exp_sets.items()},
        "exp_buried_sasa_a2": exp_p.buried_sasa_a2,
        "exp_buried_frac": exp_p.buried_frac,
        **{f"exp_{k}": v for k, v in exp_p.pharm_flags().items()},
    }
    for prefix, prof in (("s5", s5_p), ("s10", s10_p)):
        p_sets = _profile_sets(prof)
        row[f"{prefix}_buried_sasa_a2"] = prof.buried_sasa_a2
        row[f"{prefix}_buried_frac"] = prof.buried_frac
        row[f"{prefix}_delta_buried_sasa_a2"] = round(prof.buried_sasa_a2 - exp_p.buried_sasa_a2, 3)
        for k, v in prof.pharm_flags().items():
            row[f"{prefix}_{k}"] = v
        for cls_name, rset in exp_sets.items():
            tp, fp, fn, prec, rec, f1, jacc = set_prf_counts(rset, p_sets[cls_name])
            row[f"{prefix}_{cls_name}_tp"] = tp
            row[f"{prefix}_{cls_name}_fp"] = fp
            row[f"{prefix}_{cls_name}_fn"] = fn
            row[f"{prefix}_{cls_name}_f1"] = None if f1 is None else round(f1, 6)
            if cls_name in ("contacts_4a", "typed_plif"):
                row[f"{prefix}_{cls_name}_precision"] = None if prec is None else round(prec, 6)
                row[f"{prefix}_{cls_name}_recall"] = None if rec is None else round(rec, 6)
                row[f"{prefix}_{cls_name}_jaccard"] = None if jacc is None else round(jacc, 6)
    s5_f1, s10_f1 = row["s5_typed_plif_f1"], row["s10_typed_plif_f1"]
    s5_cf, s10_cf = row["s5_contacts_4a_f1"], row["s10_contacts_4a_f1"]
    row["delta_s10_minus_s5_plif_f1"] = (
        round(s10_f1 - s5_f1, 6) if (s5_f1 is not None and s10_f1 is not None) else None
    )
    row["delta_s10_minus_s5_contacts_f1"] = (
        round(s10_cf - s5_cf, 6) if (s5_cf is not None and s10_cf is not None) else None
    )
    return row


def _init_worker(ref_7h2o_pdb_str: str) -> None:
    """Initialize per-process 7H2O reference frame and silence RDKit warnings."""
    global _WORKER_REF_7H2O
    rdlogger: Any = RDLogger
    rdlogger.DisableLog("rdApp.warning")
    _WORKER_REF_7H2O = sa_align.load_reference_7h2o(Path(ref_7h2o_pdb_str))


def run_interaction_recovery_audit(
    *,
    target_ids: Iterable[str],
    unblinded_dir: Path,
    track1_physics_zip: Path,
    submission_zip: Path,
    ref_7h2o_pdb: Path,
    df_per_target: pl.DataFrame,
    df_cf: pl.DataFrame,
    target_smiles: Mapping[str, str] | None = None,
    workers: int = 8,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Run native 3D interaction recovery for S5 and S10 across all 400 targets."""
    tasks: list[tuple[str, str | None, str, str, str]] = []
    with (
        zipfile.ZipFile(track1_physics_zip, "r") as z5,
        zipfile.ZipFile(submission_zip, "r") as z10,
    ):
        for tid in sorted(target_ids):
            rpath = unblinded_dir / f"{tid}.pdb"
            if not rpath.is_file():
                raise PostmortemError(f"Missing crystal PDB for interaction audit: {tid}")
            tasks.append(
                (
                    tid,
                    target_smiles.get(tid) if target_smiles is not None else None,
                    rpath.read_text(encoding="utf-8", errors="replace"),
                    z5.read(f"{tid}.pdb").decode("utf-8", errors="replace"),
                    z10.read(f"{tid}.pdb").decode("utf-8", errors="replace"),
                )
            )
    if workers <= 1:
        _init_worker(str(ref_7h2o_pdb))
        rows = [_interaction_worker(t) for t in tasks]
    else:
        with ProcessPoolExecutor(
            max_workers=workers, initializer=_init_worker, initargs=(str(ref_7h2o_pdb),)
        ) as pool:
            rows = list(pool.map(_interaction_worker, tasks))
    df_int = pl.DataFrame(rows, infer_schema_length=None).sort("target_id")
    return df_int, summarize_interaction_recovery(df_int, df_per_target, df_cf)
