from __future__ import annotations

import math
from typing import Sequence

from ..auger_reduce.contracts import CompPair
from ..auger_reduce.service import add_pairs, exact_pair_from_terms
from ..expeller_guard.contracts import GuardVerdict
from ..oil_standard.contracts import ScaledChamberVector
from .contracts import BAND_NAMES, BandGradientBuffer, GradientAccumulator, PressRidgeModel, StepOutcome

HIGH_OIL_CULTIVARS: frozenset[str] = frozenset({"yunnan_thin", "aksu_paper"})
DEFAULT_BAND_BIASES: dict[str, float] = {
    "low_moisture": 7.6,
    "standard_press": 8.4,
    "high_oil_thin_shell": 11.4,
}


class CakeGradientService:
    def __init__(self, physical_oil_bounds: tuple[float, float] = (1.5, 28.0)) -> None:
        self._oil_low, self._oil_high = physical_oil_bounds

    def init_model(
        self,
        recipe_ver: str,
        dim: int = 6,
        ridge_lambda: float = 0.08,
        learning_rate: float = 0.045,
        max_grad_norm: float = 4.0,
        robust_delta: float = 2.0,
    ) -> PressRidgeModel:
        return PressRidgeModel(
            recipe_ver,
            dim,
            float(ridge_lambda),
            float(learning_rate),
            float(max_grad_norm),
            float(robust_delta),
            0,
            0,
            {band: tuple(0.0 for _ in range(dim)) for band in BAND_NAMES},
            dict(DEFAULT_BAND_BIASES),
        )

    def create_accumulator(self, recipe_ver: str, dim: int = 6) -> GradientAccumulator:
        buffers = {
            band: BandGradientBuffer(
                band, tuple(CompPair(0.0, 0.0) for _ in range(dim)), CompPair(0.0, 0.0), CompPair(0.0, 0.0), 0
            )
            for band in BAND_NAMES
        }
        return GradientAccumulator(recipe_ver, dim, buffers, 0, 0, 0)

    def route_band(self, vector: ScaledChamberVector) -> str:
        if vector.cultivar in HIGH_OIL_CULTIVARS or (vector.valid_mask[5] and vector.raw_features[5] >= 68.0):
            return "high_oil_thin_shell"
        if vector.valid_mask[0] and vector.raw_features[0] < 5.2:
            return "low_moisture"
        return "standard_press"

    def raw_predict(self, model: PressRidgeModel, vector: ScaledChamberVector) -> float:
        band = self.route_band(vector)
        return model.band_biases[band] + math.fsum(
            w * x for w, x in zip(model.band_weights[band], vector.scaled_features)
        )

    def predict_residual_oil(self, model: PressRidgeModel, vector: ScaledChamberVector) -> float:
        raw = self.raw_predict(model, vector)
        return max(self._oil_low, min(self._oil_high, raw))

    def _robust_derivative(self, error: float, delta: float) -> float:
        return error if abs(error) <= delta else math.copysign(delta, error)

    def accumulate_micro_batch(
        self,
        model: PressRidgeModel,
        accumulator: GradientAccumulator,
        vectors: Sequence[ScaledChamberVector],
        verdicts: Sequence[GuardVerdict],
    ) -> GradientAccumulator:
        if len(vectors) != len(verdicts):
            raise ValueError("vectors and verdicts must have equal length")
        if accumulator.recipe_ver != model.recipe_ver:
            raise ValueError(f"recipe mismatch: accumulator={accumulator.recipe_ver} vs model={model.recipe_ver}")

        per_band_w = {band: [[] for _ in range(model.dim)] for band in BAND_NAMES}
        per_band_b: dict[str, list[float]] = {band: [] for band in BAND_NAMES}
        per_band_wt: dict[str, list[float]] = {band: [] for band in BAND_NAMES}
        per_band_cnt = {band: 0 for band in BAND_NAMES}
        skipped_masked = skipped_isolated = 0

        for vec, verdict in sorted(zip(vectors, verdicts), key=lambda item: item[0].canonical_key):
            if not vec.active_press or verdict.status == "masked":
                skipped_masked += 1
                continue
            if verdict.weight <= 0.0 or verdict.status == "isolated":
                skipped_isolated += 1
                continue
            if vec.recipe_ver != model.recipe_ver:
                raise ValueError(f"vector recipe_ver {vec.recipe_ver} mismatches model {model.recipe_ver}")
            band = self.route_band(vec)
            psi = self._robust_derivative(self.raw_predict(model, vec) - vec.residual_oil_pct, model.robust_delta)
            w = float(verdict.weight)
            per_band_wt[band].append(w)
            per_band_b[band].append(w * psi)
            for idx, x_val in enumerate(vec.scaled_features):
                per_band_w[band][idx].append(w * psi * x_val)
            per_band_cnt[band] += 1

        next_buffers: dict[str, BandGradientBuffer] = {}
        for band in BAND_NAMES:
            prev = accumulator.buffers[band]
            if per_band_cnt[band] == 0:
                next_buffers[band] = prev
                continue
            next_buffers[band] = BandGradientBuffer(
                band,
                tuple(add_pairs(prev.grad_w[i], exact_pair_from_terms(per_band_w[band][i])) for i in range(model.dim)),
                add_pairs(prev.grad_b, exact_pair_from_terms(per_band_b[band])),
                add_pairs(prev.weight_sum, exact_pair_from_terms(per_band_wt[band])),
                prev.sample_count + per_band_cnt[band],
            )
        return GradientAccumulator(
            accumulator.recipe_ver,
            accumulator.dim,
            next_buffers,
            accumulator.accumulated_micro_batches + 1,
            accumulator.skipped_masked + skipped_masked,
            accumulator.skipped_isolated + skipped_isolated,
        )

    def merge_accumulators(self, left: GradientAccumulator, right: GradientAccumulator) -> GradientAccumulator:
        if left.recipe_ver != right.recipe_ver:
            raise ValueError(f"cannot merge accumulators from {left.recipe_ver} and {right.recipe_ver}")
        if left.dim != right.dim:
            raise ValueError("accumulator dimension mismatch")
        merged = {
            band: BandGradientBuffer(
                band,
                tuple(add_pairs(left.buffers[band].grad_w[i], right.buffers[band].grad_w[i]) for i in range(left.dim)),
                add_pairs(left.buffers[band].grad_b, right.buffers[band].grad_b),
                add_pairs(left.buffers[band].weight_sum, right.buffers[band].weight_sum),
                left.buffers[band].sample_count + right.buffers[band].sample_count,
            )
            for band in BAND_NAMES
        }
        return GradientAccumulator(
            left.recipe_ver,
            left.dim,
            merged,
            left.accumulated_micro_batches + right.accumulated_micro_batches,
            left.skipped_masked + right.skipped_masked,
            left.skipped_isolated + right.skipped_isolated,
        )

    def apply_accumulated_step(
        self, model: PressRidgeModel, accumulator: GradientAccumulator
    ) -> tuple[PressRidgeModel, StepOutcome, GradientAccumulator]:
        if accumulator.recipe_ver != model.recipe_ver:
            raise ValueError(f"cannot step model {model.recipe_ver} with accumulator {accumulator.recipe_ver}")

        new_weights, new_biases, grad_norms, sample_counts = {}, {}, {}, {}
        clipped_bands: list[str] = []
        total_weight_terms: list[float] = []

        for band in BAND_NAMES:
            buf = accumulator.buffers[band]
            sample_counts[band] = buf.sample_count
            w_sum = buf.weight_sum.value()
            if buf.sample_count == 0 or w_sum <= 0.0:
                new_weights[band] = model.band_weights[band]
                new_biases[band] = model.band_biases[band]
                grad_norms[band] = 0.0
                continue

            total_weight_terms.append(w_sum)
            cur_w, cur_b = model.band_weights[band], model.band_biases[band]
            g_w = [(buf.grad_w[i].value() / w_sum) + model.ridge_lambda * cur_w[i] for i in range(model.dim)]
            g_b = buf.grad_b.value() / w_sum
            norm = math.sqrt(math.fsum([v * v for v in g_w] + [g_b * g_b]))
            grad_norms[band] = norm
            if norm > model.max_grad_norm and norm > 0.0:
                scale = model.max_grad_norm / norm
                g_w = [v * scale for v in g_w]
                g_b *= scale
                clipped_bands.append(band)

            new_weights[band] = tuple(cur_w[i] - model.learning_rate * g_w[i] for i in range(model.dim))
            new_biases[band] = max(self._oil_low, min(self._oil_high, cur_b - model.learning_rate * g_b))

        next_step = model.step_count + (1 if total_weight_terms else 0)
        next_model = PressRidgeModel(
            model.recipe_ver, model.dim, model.ridge_lambda, model.learning_rate, model.max_grad_norm,
            model.robust_delta, next_step, model.version_reset_count, new_weights, new_biases,
        )
        outcome = StepOutcome(
            model.recipe_ver, next_step, grad_norms, tuple(clipped_bands), sample_counts, math.fsum(total_weight_terms)
        )
        return next_model, outcome, self.create_accumulator(model.recipe_ver, model.dim)

    def switch_recipe_version(
        self,
        model: PressRidgeModel,
        accumulator: GradientAccumulator,
        new_recipe_ver: str,
        ridge_lambda: float | None = None,
        learning_rate: float | None = None,
        max_grad_norm: float | None = None,
    ) -> tuple[PressRidgeModel, GradientAccumulator]:
        if new_recipe_ver == model.recipe_ver and accumulator.recipe_ver == new_recipe_ver:
            return model, accumulator
        fresh_model = PressRidgeModel(
            new_recipe_ver,
            model.dim,
            model.ridge_lambda if ridge_lambda is None else float(ridge_lambda),
            model.learning_rate if learning_rate is None else float(learning_rate),
            model.max_grad_norm if max_grad_norm is None else float(max_grad_norm),
            model.robust_delta,
            0,
            model.version_reset_count + 1,
            {band: tuple(0.0 for _ in range(model.dim)) for band in BAND_NAMES},
            dict(DEFAULT_BAND_BIASES),
        )
        return fresh_model, self.create_accumulator(new_recipe_ver, model.dim)
