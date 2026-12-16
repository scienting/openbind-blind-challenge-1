# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Murcko-scaffold isolation, Morgan fingerprints, and adaptive PAM holo cluster kernel."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray
from rdkit import Chem, DataStructs
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

from scienting.openbind1.risk_triage.types import HoloClusterKernel

_MURCKO: Any = MurckoScaffold


def murcko_scaffolds(smiles: str) -> tuple[str, str]:
    """Return chirality-stripped (exact_murcko_smiles, generic_murcko_smiles)."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        msg = f"Invalid SMILES for Murcko scaffold extraction: {smiles!r}"
        raise ValueError(msg)
    core_mol = _MURCKO.GetScaffoldForMol(mol)
    if core_mol is None or core_mol.GetNumAtoms() == 0:
        return ("__ACYCLIC__", "__ACYCLIC__")
    exact = str(Chem.MolToSmiles(core_mol, isomericSmiles=False, canonical=True))
    gen = _MURCKO.MakeScaffoldGeneric(core_mol)
    generic = str(Chem.MolToSmiles(gen, isomericSmiles=False, canonical=True))
    return (exact, generic)


def morgan_fp(smiles: str) -> DataStructs.ExplicitBitVect:
    """Compute canonical 2048-bit RDKit Morgan radius-2 fingerprint."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        msg = f"Invalid SMILES for Morgan fingerprint: {smiles!r}"
        raise ValueError(msg)
    return rdMolDescriptors.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)


def build_strict_murcko_folds(
    scaffolds: Sequence[tuple[str, str]],
    *,
    n_folds: int = 5,
) -> NDArray[np.int32]:
    """Partition targets into balanced folds with zero exact or generic Murcko overlap."""
    n = len(scaffolds)
    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    by_exact: dict[str, int] = {}
    by_gen: dict[str, int] = {}
    for i, (ex, gn) in enumerate(scaffolds):
        if ex in by_exact:
            _union(i, by_exact[ex])
        else:
            by_exact[ex] = i
        if gn in by_gen:
            _union(i, by_gen[gn])
        else:
            by_gen[gn] = i

    comps: dict[int, list[int]] = {}
    for i in range(n):
        comps.setdefault(_find(i), []).append(i)
    comp_list = sorted(comps.values(), key=lambda c: (-len(c), c[0]))
    fold_sizes = [0] * n_folds
    fold_id = np.zeros(n, dtype=np.int32)
    for comp in comp_list:
        f = int(np.argmin(fold_sizes))
        for idx in comp:
            fold_id[idx] = f
        fold_sizes[f] += len(comp)
    return fold_id


def deterministic_pam_kmedoids(
    dist_mat: NDArray[np.float64],
    k: int,
) -> tuple[list[int], list[list[int]]]:
    """Run deterministic PAM k-medoids clustering on a symmetric dissimilarity matrix."""
    n = dist_mat.shape[0]
    if n == 0:
        return [], []
    k_eff = min(n, max(1, k))
    medoids = [int(np.argmin(dist_mat.sum(axis=1)))]
    while len(medoids) < k_eff:
        d_to_med = dist_mat[:, medoids].min(axis=1)
        best_c = -1
        best_gain = -1.0
        for cand in range(n):
            if cand in medoids:
                continue
            gain = float(np.sum(np.maximum(0.0, d_to_med - dist_mat[:, cand])))
            if gain > best_gain:
                best_gain = gain
                best_c = cand
        if best_c < 0:
            break
        medoids.append(best_c)
    for _ in range(20):
        assign = np.argmin(dist_mat[:, medoids], axis=1)
        cur_cost = float(np.sum(dist_mat[np.arange(n), [medoids[int(a)] for a in assign]]))
        improved = False
        for slot in range(len(medoids)):
            members = np.where(assign == slot)[0]
            if len(members) == 0:
                continue
            sub = dist_mat[np.ix_(members, members)].sum(axis=1)
            new_m = int(members[int(np.argmin(sub))])
            if new_m != medoids[slot]:
                cand_meds = list(medoids)
                cand_meds[slot] = new_m
                new_assign = np.argmin(dist_mat[:, cand_meds], axis=1)
                new_cost = float(
                    np.sum(dist_mat[np.arange(n), [cand_meds[int(a)] for a in new_assign]])
                )
                if new_cost < cur_cost - 1e-12:
                    medoids = cand_meds
                    cur_cost = new_cost
                    improved = True
        if not improved:
            break
    assign = np.argmin(dist_mat[:, medoids], axis=1)
    clusters = [[int(x) for x in np.where(assign == s)[0]] for s in range(len(medoids))]
    return medoids, clusters


def fit_holo_cluster_kernel(
    holo_lp_mat: NDArray[np.float64],
    holo_quadrants: Sequence[str],
    train_indices: NDArray[np.int32],
    *,
    target_k: int = 32,
) -> HoloClusterKernel:
    """Fit adaptive per-quadrant PAM k-medoids strictly on ``train_indices``."""
    n_train = len(train_indices)
    canonical_quads = ("compact_t", "expanded_t", "compact_g-", "expanded_g-")
    medoids_global: list[int] = []
    cluster_of_local = np.zeros(n_train, dtype=np.int32)
    cluster_n_list: list[int] = []
    cluster_var_list: list[float] = []
    quad_of_cluster: list[str] = []

    local_by_quad: dict[str, list[int]] = {q: [] for q in canonical_quads}
    for loc_i, g_i in enumerate(train_indices):
        local_by_quad.setdefault(holo_quadrants[int(g_i)], []).append(loc_i)
    ordered_quads = list(canonical_quads) + sorted(
        q for q in local_by_quad if q not in canonical_quads
    )

    quad_pooled_sq: dict[str, list[float]] = {q: [] for q in ordered_quads}
    all_pooled_sq: list[float] = []
    for q in ordered_quads:
        loc_list = local_by_quad.get(q, [])
        n_q = len(loc_list)
        if n_q == 0:
            continue
        k_q = min(n_q, max(1, round(target_k * n_q / max(1, n_train))))
        g_sub = train_indices[loc_list]
        d_sub = np.clip(1.0 - holo_lp_mat[np.ix_(g_sub, g_sub)], 0.0, 1.0)
        meds_sub, clusts_sub = deterministic_pam_kmedoids(d_sub, k_q)
        for m_s, members_s in zip(meds_sub, clusts_sub, strict=True):
            c_id = len(medoids_global)
            m_g = int(g_sub[m_s])
            medoids_global.append(m_g)
            quad_of_cluster.append(q)
            cluster_n_list.append(len(members_s))
            sq_diffs: list[float] = []
            for mem_s in members_s:
                cluster_of_local[loc_list[mem_s]] = c_id
                mem_g = int(g_sub[mem_s])
                if mem_g != m_g:
                    sq_diffs.append(float((1.0 - holo_lp_mat[mem_g, m_g]) ** 2))
            if len(members_s) >= 2:
                cluster_var_list.append(float(sum(sq_diffs) / len(members_s)))
                quad_pooled_sq[q].extend(sq_diffs)
                all_pooled_sq.extend(sq_diffs)
            else:
                cluster_var_list.append(-1.0)

    global_var = float(np.mean(all_pooled_sq)) if all_pooled_sq else 0.0004
    for c_id, var_r in enumerate(cluster_var_list):
        if var_r < 0.0:
            q_sq = quad_pooled_sq.get(quad_of_cluster[c_id], [])
            cluster_var_list[c_id] = float(np.mean(q_sq)) if q_sq else global_var

    c_n = np.asarray(cluster_n_list, dtype=np.float64)
    return HoloClusterKernel(
        holo_indices=np.asarray(train_indices, dtype=np.int32),
        medoid_global_idx=np.asarray(medoids_global, dtype=np.int32),
        cluster_of_local_h=cluster_of_local,
        cluster_n=c_n,
        cluster_var=np.asarray(cluster_var_list, dtype=np.float64),
        pi0=c_n / float(np.sum(c_n)),
    )


def eval_holo_kernel_for_target(
    tanimoto_to_all_holo: NDArray[np.float64],
    lp_to_medoids: NDArray[np.float64],
    kernel: HoloClusterKernel,
    *,
    gamma_lp: float = 8.0,
) -> tuple[float, float, NDArray[np.float64], float]:
    """Evaluate Law-of-Total-Variance holo lDDT-LP mixture preserving cluster multiplicities."""
    t_sub = tanimoto_to_all_holo[kernel.holo_indices]
    logits = gamma_lp * (t_sub - float(np.max(t_sub)))
    w_h = np.exp(logits)
    w_h /= float(np.sum(w_h))
    n_eff = float(1.0 / np.sum(w_h**2))
    alpha_r = np.zeros(len(kernel.medoid_global_idx), dtype=np.float64)
    np.add.at(alpha_r, kernel.cluster_of_local_h, w_h)
    mu = float(np.sum(alpha_r * lp_to_medoids))
    var_tot = float(
        np.sum(alpha_r * kernel.cluster_var) + np.sum(alpha_r * (lp_to_medoids - mu) ** 2)
    )
    return mu, var_tot, alpha_r, n_eff
