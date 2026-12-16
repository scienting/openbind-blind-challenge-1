# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Multi-template MCS placement, non-MCS tail rotamers, and analytical candidate ranking."""

from __future__ import annotations

import math
import tempfile
from collections.abc import Sequence
from pathlib import Path

import gemmi
import numpy as np
from numpy.typing import NDArray
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator, rdFMCS, rdMolTransforms

from scienting.openbind1.physics.conformer_guard import (
    embed_constrained_with_chiral_guard,
    verify_3d_stereo_and_sp3,
)
from scienting.openbind1.physics.mechanics import (
    check_orthosteric_site_gate,
    compute_pocket_contact_burial_score,
    extract_heavy_xyz_and_z,
    protein_field_mmff94_minimize,
)
from scienting.openbind1.physics.pocket_pca import select_best_clean_receptor
from scienting.openbind1.physics.types import (
    MIN_SYM_CLEARANCE_ANG,
    HoloTemplateRecord,
    PoseCandidate,
    ReceptorMicrostate,
)
from scienting.openbind1.validation.gates import _run_posebusters_dock

TAIL_ROTAMER_ANGLES_DEG: tuple[float, ...] = (-120.0, 0.0, 120.0)
ROTATABLE_BOND_SMARTS: str = "[!$(*#*)&!D1]-&!@[!$(*#*)&!D1]"


def _load_template_mol_and_xyz(
    tmpl: HoloTemplateRecord,
) -> tuple[Chem.Mol, NDArray[np.float64]] | None:
    suppl = Chem.SDMolSupplier(str(tmpl.sdf_path), removeHs=True, sanitize=True)
    if len(suppl) == 0 or suppl[0] is None:
        return None
    mol = Chem.RemoveAllHs(suppl[0])
    if mol.GetNumConformers() == 0:
        return None
    pts, _ = extract_heavy_xyz_and_z(mol)
    return mol, pts


def enumerate_non_mcs_tail_rotamers(
    lig_mol: Chem.Mol,
    core_indices: Sequence[int],
    rec_st: gemmi.Structure,
    smiles: str,
    *,
    sym_wall_xyz: NDArray[np.float64] | None = None,
    max_rotamers: int = 6,
) -> list[Chem.Mol]:
    """Enumerate discrete torsion rotamers on non-MCS rotatable bonds outside ``core_indices``."""
    core_set = {int(i) for i in core_indices}
    rot_patt = Chem.MolFromSmarts(ROTATABLE_BOND_SMARTS)
    if rot_patt is None:
        return []
    matches = lig_mol.GetSubstructMatches(rot_patt)
    tail_bonds = [
        (int(a1), int(a2)) for a1, a2 in matches if not (a1 in core_set and a2 in core_set)
    ]
    if not tail_bonds:
        return []

    scored: list[tuple[float, Chem.Mol]] = []
    for b_idx, (i_a, i_b) in enumerate(tail_bonds[:2]):
        at_a = lig_mol.GetAtomWithIdx(i_a)
        at_b = lig_mol.GetAtomWithIdx(i_b)
        nbs_a = [
            n.GetIdx() for n in at_a.GetNeighbors() if n.GetIdx() != i_b and n.GetAtomicNum() > 1
        ]
        nbs_b = [
            n.GetIdx() for n in at_b.GetNeighbors() if n.GetIdx() != i_a and n.GetAtomicNum() > 1
        ]
        if not nbs_a or not nbs_b:
            continue
        i0, i3 = nbs_a[0], nbs_b[0]
        cur_deg = float(rdMolTransforms.GetDihedralDeg(lig_mol.GetConformer(), i0, i_a, i_b, i3))
        for delta in TAIL_ROTAMER_ANGLES_DEG:
            if abs(delta) < 1e-3:
                continue
            cand = Chem.Mol(lig_mol)
            rdMolTransforms.SetDihedralDeg(cand.GetConformer(), i0, i_a, i_b, i3, cur_deg + delta)
            relaxed, _ = protein_field_mmff94_minimize(
                cand,
                rec_st,
                core_atom_indices=core_indices,
                sym_wall_xyz=sym_wall_xyz,
                max_iters=150,
            )
            ok_st, _ = verify_3d_stereo_and_sp3(relaxed, smiles)
            if not ok_st:
                continue
            burial = compute_pocket_contact_burial_score(
                relaxed, rec_st, smiles, sym_wall_xyz=sym_wall_xyz
            )
            scored.append((burial["pocket_contact_score"] - 0.01 * b_idx, relaxed))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [m for _, m in scored[:max_rotamers]]


def _deduplicate_candidates_by_rmsd(
    candidates: list[PoseCandidate],
    *,
    min_rmsd_a: float = 0.75,
    max_keep: int = 8,
) -> list[PoseCandidate]:
    kept: list[PoseCandidate] = []
    kept_xyz: list[NDArray[np.float64]] = []
    for cand in candidates:
        xyz, _ = extract_heavy_xyz_and_z(cand.lig_mol)
        if len(xyz) == 0:
            continue
        is_dup = False
        for ref_xyz in kept_xyz:
            if ref_xyz.shape == xyz.shape:
                rmsd = float(np.sqrt(np.mean(np.sum((xyz - ref_xyz) ** 2, axis=1))))
                if rmsd < min_rmsd_a:
                    is_dup = True
                    break
        if not is_dup:
            kept.append(cand)
            kept_xyz.append(xyz)
        if len(kept) >= max_keep:
            break
    return kept


def generate_template_candidates(
    smiles: str,
    templates: Sequence[HoloTemplateRecord],
    microstates: dict[str, ReceptorMicrostate],
    *,
    sym_wall_xyz: NDArray[np.float64] | None = None,
    top_k_templates: int = 6,
    max_candidates: int = 8,
    include_tail_rotamers: bool = True,
) -> list[PoseCandidate]:
    """Generate protein-field-minimized template-guided poses across Pocket-PCA microstates."""
    qmol = Chem.MolFromSmiles(smiles)
    if qmol is None:
        return []
    qmol = Chem.RemoveAllHs(qmol)
    n_q = qmol.GetNumHeavyAtoms()
    mgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    qfp = mgen.GetFingerprint(qmol)

    pre_scored: list[tuple[float, HoloTemplateRecord, Chem.Mol, NDArray[np.float64]]] = []
    for tmpl in templates:
        loaded = _load_template_mol_and_xyz(tmpl)
        if loaded is None:
            continue
        tmol, txyz = loaded
        tfp = mgen.GetFingerprint(tmol)
        tan = float(DataStructs.TanimotoSimilarity(qfp, tfp))
        pre_scored.append((tan + 0.10 * tmpl.w_xray, tmpl, tmol, txyz))
    pre_scored.sort(key=lambda item: item[0], reverse=True)

    mcs_hits: list[
        tuple[
            tuple[float, float, float],
            HoloTemplateRecord,
            Chem.Mol,
            NDArray[np.float64],
            str,
            float,
        ]
    ] = []
    for _, tmpl, tmol, txyz in pre_scored[:30]:
        mcs = rdFMCS.FindMCS(
            [qmol, tmol],
            ringMatchesRingOnly=True,
            completeRingsOnly=True,
            timeout=2,
        )
        if mcs.numAtoms < 5 or not mcs.smartsString:
            continue
        q_cov = float(mcs.numAtoms) / max(1.0, float(n_q))
        t_cov = float(mcs.numAtoms) / max(1.0, float(tmol.GetNumHeavyAtoms()))
        sym_cov = 2.0 * q_cov * t_cov / max(1e-8, q_cov + t_cov)
        tfp = mgen.GetFingerprint(tmol)
        tan = float(DataStructs.TanimotoSimilarity(qfp, tfp))
        mcs_hits.append(
            ((sym_cov, q_cov, tan + 0.1 * tmpl.w_xray), tmpl, tmol, txyz, mcs.smartsString, tan)
        )

    mcs_hits.sort(key=lambda item: item[0], reverse=True)

    candidates: list[PoseCandidate] = []
    for t_rank, ((sym_cov, q_cov, _), tmpl, tmol, txyz, smarts, tan) in enumerate(
        mcs_hits[:top_k_templates]
    ):
        patt = Chem.MolFromSmarts(smarts)
        if patt is None:
            continue
        q_matches = qmol.GetSubstructMatches(patt, uniquify=True)
        t_matches = tmol.GetSubstructMatches(patt, uniquify=True)
        if not q_matches or not t_matches:
            continue

        donor_st: gemmi.Structure | None = None
        if tmpl.rec_pdb_path.is_file():
            donor_st = gemmi.read_structure(str(tmpl.rec_pdb_path))
            donor_st.setup_entities()
            donor_st.remove_alternative_conformations()
        rec_key, rec_st = select_best_clean_receptor(donor_st, microstates)

        q_match = q_matches[0]
        for m_idx, t_match in enumerate(t_matches[:2]):
            cmap = {int(qi): txyz[int(ti)] for qi, ti in zip(q_match, t_match, strict=True)}
            core_idxs = tuple(sorted(cmap.keys()))
            confs = embed_constrained_with_chiral_guard(
                qmol, smiles, cmap, num_confs=6, seed=42 + 17 * t_rank + m_idx
            )
            if not confs:
                continue

            best_mol: Chem.Mol | None = None
            best_burial: dict[str, float] | None = None
            for cmol in confs[:3]:
                rel_mol, _ = protein_field_mmff94_minimize(
                    cmol,
                    rec_st,
                    core_atom_indices=core_idxs,
                    sym_wall_xyz=sym_wall_xyz,
                )
                ok_st, _ = verify_3d_stereo_and_sp3(rel_mol, smiles)
                if not ok_st:
                    continue
                burial = compute_pocket_contact_burial_score(
                    rel_mol, rec_st, smiles, sym_wall_xyz=sym_wall_xyz
                )
                if (
                    best_burial is None
                    or burial["pocket_contact_score"] > best_burial["pocket_contact_score"]
                ):
                    best_mol = rel_mol
                    best_burial = burial

            if best_mol is None or best_burial is None:
                continue

            min_sw = float(best_burial["min_sym_dist"])
            cand = PoseCandidate(
                pose_id=f"tmpl_{t_rank:02d}_{m_idx}_{tmpl.tag}",
                source="template_mcs",
                receptor_key=rec_key,
                tmpl_tag=tmpl.tag,
                tmpl_tier=tmpl.benchmark_tier,
                lig_mol=best_mol,
                rec_st=rec_st,
                q_cov=round(q_cov, 4),
                sym_cov=round(sym_cov, 4),
                tanimoto=round(tan, 4),
                core_atom_indices=core_idxs,
                pocket_contact_score=float(best_burial["pocket_contact_score"]),
                site_gate_ok=check_orthosteric_site_gate(best_mol),
                chirality_ok=True,
                sym_clearance_ok=(not math.isfinite(min_sw)) or (min_sw >= MIN_SYM_CLEARANCE_ANG),
                min_sym_dist_a=min_sw,
            )
            candidates.append(cand)

            if include_tail_rotamers and t_rank == 0 and m_idx == 0 and q_cov < 0.98:
                rot_mols = enumerate_non_mcs_tail_rotamers(
                    best_mol,
                    core_idxs,
                    rec_st,
                    smiles,
                    sym_wall_xyz=sym_wall_xyz,
                    max_rotamers=4,
                )
                for r_i, rm in enumerate(rot_mols):
                    rb = compute_pocket_contact_burial_score(
                        rm, rec_st, smiles, sym_wall_xyz=sym_wall_xyz
                    )
                    r_sw = float(rb["min_sym_dist"])
                    candidates.append(
                        PoseCandidate(
                            pose_id=f"tailrot_{r_i:02d}_{tmpl.tag}",
                            source="tail_rotamer",
                            receptor_key=rec_key,
                            tmpl_tag=tmpl.tag,
                            tmpl_tier=tmpl.benchmark_tier,
                            lig_mol=rm,
                            rec_st=rec_st,
                            q_cov=round(q_cov, 4),
                            sym_cov=round(sym_cov, 4),
                            tanimoto=round(tan, 4),
                            core_atom_indices=core_idxs,
                            pocket_contact_score=float(rb["pocket_contact_score"]),
                            site_gate_ok=check_orthosteric_site_gate(rm),
                            chirality_ok=True,
                            sym_clearance_ok=(not math.isfinite(r_sw))
                            or (r_sw >= MIN_SYM_CLEARANCE_ANG),
                            min_sym_dist_a=r_sw,
                        )
                    )

    candidates.sort(
        key=lambda c: (
            0 if (c.site_gate_ok and c.chirality_ok and c.sym_clearance_ok) else 1,
            -c.sym_cov,
            -c.pocket_contact_score,
            -c.q_cov,
        )
    )
    return _deduplicate_candidates_by_rmsd(candidates, max_keep=max_candidates)


def evaluate_lazy_posebusters(
    candidates: list[PoseCandidate],
    microstates: dict[str, ReceptorMicrostate],
    *,
    top_k: int = 6,
) -> list[PoseCandidate]:
    """Run PoseBusters dock validity on top-K candidates and demote failing poses behind passes."""
    pb_pass: list[PoseCandidate] = []
    pb_fail: list[PoseCandidate] = []
    rest: list[PoseCandidate] = []
    for idx, cand in enumerate(candidates):
        if len(pb_pass) >= top_k:
            rest.extend(candidates[idx:])
            break
        if cand.posebusters_ok is None:
            ms = microstates.get(cand.receptor_key)
            if ms is not None and ms.clean_pdb_path.is_file():
                ok_pb, _, _ = _run_posebusters_dock(
                    Chem.RemoveAllHs(cand.lig_mol), ms.clean_pdb_path
                )
                cand.posebusters_ok = bool(ok_pb)
            else:
                with tempfile.NamedTemporaryFile(suffix=".pdb", mode="w", encoding="utf-8") as tmp:
                    tmp.write(cand.rec_st.make_pdb_string())
                    tmp.flush()
                    ok_pb, _, _ = _run_posebusters_dock(
                        Chem.RemoveAllHs(cand.lig_mol), Path(tmp.name)
                    )
                    cand.posebusters_ok = bool(ok_pb)
        if cand.posebusters_ok:
            pb_pass.append(cand)
        else:
            pb_fail.append(cand)
    return pb_pass + rest + pb_fail
