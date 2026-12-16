# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Calibrated empirical-Bayes soft Tyr161/Asp129 receptor-state prior and co-fold pocket auditor."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from scienting.openbind1.pocket_prior.featurizer import featurize_s1_ligand
from scienting.openbind1.pocket_prior.types import (
    ASP129_GMINUS_QUADRANTS,
    DEFAULT_BULK_MISMATCH_PENALTY,
    DEFAULT_CHARGE_MISMATCH_PENALTY,
    DEFAULT_LAPLACE_PRIOR_WEIGHT,
    DEFAULT_MIN_SIMILARITY_CUTOFF,
    DEFAULT_TANIMOTO_BANDWIDTH,
    DISCREPANCY_MAX_OBSERVED_PROB,
    DISCREPANCY_MIN_MODAL_PROB,
    DISCREPANCY_MIN_NEFF,
    EXPANDED_QUADRANTS,
    QUADRANT_LABELS,
    CofoldPocketAuditRecord,
    HoloTrainingExample,
    PocketPriorError,
    QuadrantPriorPrediction,
    S1LigandDescriptor,
    ScaffoldCVSummary,
)


def _tanimoto_bits(bits_a: frozenset[int], bits_b: frozenset[int]) -> float:
    """Compute exact Tanimoto similarity between two Morgan fingerprint bit sets."""
    if not bits_a and not bits_b:
        return 1.0
    union = len(bits_a | bits_b)
    if union == 0:
        return 0.0
    return float(len(bits_a & bits_b)) / float(union)


def _shannon_entropy_bits(probs: Sequence[float]) -> float:
    """Compute base-2 Shannon entropy in bits over a valid probability simplex."""
    ent = 0.0
    for p in probs:
        if p > 0.0:
            ent -= p * math.log2(p)
    return ent


class SoftReceptorStatePrior:
    """Dirichlet-smoothed similarity-kernel empirical-Bayes prior over cZiPro pocket quadrants.

    Predicts coherent soft probabilities over ``('compact_t', 'expanded_t', 'compact_g-',
    'expanded_g-')`` plus marginals ``P(Tyr161=expanded | ligand)`` and
    ``P(Asp129=g- | ligand)`` using strictly pre-cutoff holo examples, reverting smoothly
    toward empirical base rates when a query has low similarity (``N_eff -> 0``).
    """

    def __init__(
        self,
        examples: Sequence[HoloTrainingExample],
        *,
        laplace_prior_weight: float = DEFAULT_LAPLACE_PRIOR_WEIGHT,
        tanimoto_bandwidth: float = DEFAULT_TANIMOTO_BANDWIDTH,
        charge_mismatch_penalty: float = DEFAULT_CHARGE_MISMATCH_PENALTY,
        bulk_mismatch_penalty: float = DEFAULT_BULK_MISMATCH_PENALTY,
        min_similarity_cutoff: float = DEFAULT_MIN_SIMILARITY_CUTOFF,
    ) -> None:
        """Fit an immutable soft receptor-state prior from pre-cutoff closed P 4_3 2 2 crystals."""
        if not examples:
            msg = "SoftReceptorStatePrior requires at least 1 holo training example"
            raise PocketPriorError(msg)
        if laplace_prior_weight <= 0.0 or tanimoto_bandwidth <= 0.0:
            msg = "laplace_prior_weight and tanimoto_bandwidth must be strictly positive"
            raise PocketPriorError(msg)

        self._examples: tuple[HoloTrainingExample, ...] = tuple(examples)
        self._alpha: float = float(laplace_prior_weight)
        self._bandwidth: float = float(tanimoto_bandwidth)
        self._charge_pen: float = float(charge_mismatch_penalty)
        self._bulk_pen: float = float(bulk_mismatch_penalty)
        self._min_sim: float = float(min_similarity_cutoff)

        counts = dict.fromkeys(QUADRANT_LABELS, 0.0)
        for ex in self._examples:
            if ex.quadrant not in counts:
                msg = f"Unsupported quadrant label in training set: {ex.quadrant!r}"
                raise PocketPriorError(msg)
            counts[ex.quadrant] += 1.0
        n_total = float(len(self._examples))
        self._base_rates: dict[str, float] = {q: counts[q] / n_total for q in QUADRANT_LABELS}

    @property
    def base_rates(self) -> dict[str, float]:
        """Return empirical base rates across the 4 closed-cZiPro quadrants."""
        return dict(self._base_rates)

    @property
    def n_training_examples(self) -> int:
        """Return number of pre-cutoff holo complexes backing this prior."""
        return len(self._examples)

    def predict_descriptor(
        self,
        *,
        query_id: str,
        descriptor: S1LigandDescriptor,
        exclude_scaffold: str | None = None,
        exclude_entry_ids: frozenset[str] = frozenset(),
    ) -> QuadrantPriorPrediction:
        """Predict soft quadrant probabilities and epistemic confidence for a featurized ligand."""
        weights: list[float] = []
        weighted_quads = {q: self._alpha * self._base_rates[q] for q in QUADRANT_LABELS}
        max_sim = 0.0
        nearest_id: str | None = None

        for ex in self._examples:
            if exclude_scaffold is not None and ex.descriptor.murcko_scaffold == exclude_scaffold:
                continue
            if ex.entry_id in exclude_entry_ids:
                continue
            sim = _tanimoto_bits(descriptor.ecfp4_on_bits, ex.descriptor.ecfp4_on_bits)
            if sim > max_sim:
                max_sim = sim
                nearest_id = ex.entry_id
            if sim < self._min_sim:
                continue
            dq = abs(descriptor.formal_charge_ph48 - ex.descriptor.formal_charge_ph48)
            d_asa = abs(descriptor.labute_asa - ex.descriptor.labute_asa) / 100.0
            w = math.exp(
                (sim - 1.0) / self._bandwidth - self._charge_pen * dq - self._bulk_pen * d_asa
            )
            weights.append(w)
            weighted_quads[ex.quadrant] += w

        denom = sum(weighted_quads.values())
        probs = {q: weighted_quads[q] / denom for q in QUADRANT_LABELS}
        p_exp = sum(probs[q] for q in EXPANDED_QUADRANTS)
        p_gminus = sum(probs[q] for q in ASP129_GMINUS_QUADRANTS)
        modal = max(QUADRANT_LABELS, key=lambda q: (probs[q], -QUADRANT_LABELS.index(q)))

        # Similarity-discounted effective evidence mass (sum of unnormalized kernel weights in
        # (0, 1], bounded above by Kish's dispersion N_eff). Because w_i <= 1, sum(w_i) measures
        # exact equivalent identical-analog pseudo-counts added to the Dirichlet prior alpha,
        # ensuring distant non-analogs decay smoothly toward N_eff -> 0 (closes REV-006).
        if weights:
            w_arr = np.array(weights, dtype=np.float64)
            w_sum = float(np.sum(w_arr))
            w_sq = float(np.sum(w_arr * w_arr))
            kish = (w_sum * w_sum / w_sq) if w_sq > 0.0 else 0.0
            n_eff = min(w_sum, kish)
        else:
            n_eff = 0.0

        return QuadrantPriorPrediction(
            query_id=query_id,
            quadrant_probs=probs,
            p_tyr161_expanded=p_exp,
            p_asp129_gminus=p_gminus,
            modal_quadrant=modal,
            shannon_entropy_bits=_shannon_entropy_bits([probs[q] for q in QUADRANT_LABELS]),
            effective_neighbor_count=n_eff,
            max_tanimoto_to_holo=max_sim,
            nearest_holo_entry_id=nearest_id,
        )

    def predict_smiles(self, *, query_id: str, smiles: str) -> QuadrantPriorPrediction:
        """Featurize a ligand SMILES at pH 4.8 and return its soft receptor-state posterior."""
        return self.predict_descriptor(query_id=query_id, descriptor=featurize_s1_ligand(smiles))

    def evaluate_leave_one_scaffold_out_cv(self) -> ScaffoldCVSummary:
        """Evaluate strict leave-one-Murcko-scaffold-out CV against the empirical null baseline."""
        scaffolds = sorted({ex.descriptor.murcko_scaffold for ex in self._examples})
        if len(scaffolds) < 2:
            msg = "Leave-one-scaffold-out CV requires at least 2 distinct Murcko scaffolds"
            raise PocketPriorError(msg)

        q_brier_m: list[float] = []
        q_brier_0: list[float] = []
        t_brier_m: list[float] = []
        t_brier_0: list[float] = []
        a_brier_m: list[float] = []
        a_brier_0: list[float] = []
        ll_m: list[float] = []
        ll_0: list[float] = []
        neffs: list[float] = []
        eps = 1.0e-12

        for scaf in scaffolds:
            train = [ex for ex in self._examples if ex.descriptor.murcko_scaffold != scaf]
            held = [ex for ex in self._examples if ex.descriptor.murcko_scaffold == scaf]
            fold_model = SoftReceptorStatePrior(
                train,
                laplace_prior_weight=self._alpha,
                tanimoto_bandwidth=self._bandwidth,
                charge_mismatch_penalty=self._charge_pen,
                bulk_mismatch_penalty=self._bulk_pen,
                min_similarity_cutoff=self._min_sim,
            )
            null_rates = fold_model.base_rates
            null_exp = sum(null_rates[q] for q in EXPANDED_QUADRANTS)
            null_gm = sum(null_rates[q] for q in ASP129_GMINUS_QUADRANTS)

            for ex in held:
                pred = fold_model.predict_descriptor(query_id=ex.entry_id, descriptor=ex.descriptor)
                y_exp = 1.0 if ex.quadrant in EXPANDED_QUADRANTS else 0.0
                y_gm = 1.0 if ex.quadrant in ASP129_GMINUS_QUADRANTS else 0.0

                q_brier_m.append(
                    sum(
                        (pred.quadrant_probs[q] - (1.0 if q == ex.quadrant else 0.0)) ** 2
                        for q in QUADRANT_LABELS
                    )
                )
                q_brier_0.append(
                    sum(
                        (null_rates[q] - (1.0 if q == ex.quadrant else 0.0)) ** 2
                        for q in QUADRANT_LABELS
                    )
                )
                t_brier_m.append((pred.p_tyr161_expanded - y_exp) ** 2)
                t_brier_0.append((null_exp - y_exp) ** 2)
                a_brier_m.append((pred.p_asp129_gminus - y_gm) ** 2)
                a_brier_0.append((null_gm - y_gm) ** 2)
                ll_m.append(-math.log(max(eps, pred.quadrant_probs[ex.quadrant])))
                ll_0.append(-math.log(max(eps, null_rates[ex.quadrant])))
                neffs.append(pred.effective_neighbor_count)

        return ScaffoldCVSummary(
            n_examples=len(self._examples),
            n_unique_scaffolds=len(scaffolds),
            quadrant_brier_model=float(np.mean(q_brier_m)),
            quadrant_brier_null=float(np.mean(q_brier_0)),
            tyr161_brier_model=float(np.mean(t_brier_m)),
            tyr161_brier_null=float(np.mean(t_brier_0)),
            asp129_brier_model=float(np.mean(a_brier_m)),
            asp129_brier_null=float(np.mean(a_brier_0)),
            quadrant_logloss_model=float(np.mean(ll_m)),
            quadrant_logloss_null=float(np.mean(ll_0)),
            mean_effective_neighbor_count=float(np.mean(neffs)),
        )

    def audit_cofold_pocket_state(
        self,
        *,
        target_id: str,
        smiles: str,
        observed_quadrant: str,
        observed_tyr161_oh_shift_a: float | None = None,
        observed_asp129_chi1_deg: float | None = None,
        min_neff: float = DISCREPANCY_MIN_NEFF,
        max_observed_prob: float = DISCREPANCY_MAX_OBSERVED_PROB,
        min_modal_prob: float = DISCREPANCY_MIN_MODAL_PROB,
    ) -> CofoldPocketAuditRecord:
        """Compare a predicted co-fold receptor state against the soft holo prior."""
        pred = self.predict_smiles(query_id=target_id, smiles=smiles)
        p_obs = pred.quadrant_probs.get(observed_quadrant, 0.0)
        p_mod = pred.quadrant_probs[pred.modal_quadrant]
        discrepancy = bool(
            observed_quadrant != pred.modal_quadrant
            and pred.effective_neighbor_count >= min_neff
            and p_obs < max_observed_prob
            and p_mod >= min_modal_prob
        )
        return CofoldPocketAuditRecord(
            target_id=target_id,
            observed_quadrant=observed_quadrant,
            observed_tyr161_oh_shift_a=observed_tyr161_oh_shift_a,
            observed_asp129_chi1_deg=observed_asp129_chi1_deg,
            prior_modal_quadrant=pred.modal_quadrant,
            p_observed_quadrant=p_obs,
            p_modal_quadrant=p_mod,
            effective_neighbor_count=pred.effective_neighbor_count,
            is_induced_fit_discrepancy=discrepancy,
        )
