from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..auger_reduce.contracts import CompPair

BAND_NAMES: tuple[str, ...] = ("low_moisture", "standard_press", "high_oil_thin_shell")


@dataclass(frozen=True)
class PressRidgeModel:
    recipe_ver: str
    dim: int
    ridge_lambda: float
    learning_rate: float
    max_grad_norm: float
    robust_delta: float
    step_count: int
    version_reset_count: int
    band_weights: dict[str, tuple[float, ...]]
    band_biases: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "recipe_ver": self.recipe_ver,
            "dim": self.dim,
            "ridge_lambda": self.ridge_lambda,
            "learning_rate": self.learning_rate,
            "max_grad_norm": self.max_grad_norm,
            "robust_delta": self.robust_delta,
            "step_count": self.step_count,
            "version_reset_count": self.version_reset_count,
            "band_weights": {k: list(v) for k, v in sorted(self.band_weights.items())},
            "band_biases": dict(sorted(self.band_biases.items())),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> PressRidgeModel:
        return cls(
            str(payload["recipe_ver"]),
            int(payload.get("dim", 6)),
            float(payload.get("ridge_lambda", 0.08)),
            float(payload.get("learning_rate", 0.045)),
            float(payload.get("max_grad_norm", 4.0)),
            float(payload.get("robust_delta", 2.0)),
            int(payload.get("step_count", 0)),
            int(payload.get("version_reset_count", 0)),
            {str(k): tuple(float(x) for x in v) for k, v in payload["band_weights"].items()},
            {str(k): float(v) for k, v in payload["band_biases"].items()},
        )


@dataclass(frozen=True)
class BandGradientBuffer:
    band: str
    grad_w: tuple[CompPair, ...]
    grad_b: CompPair
    weight_sum: CompPair
    sample_count: int


@dataclass(frozen=True)
class GradientAccumulator:
    recipe_ver: str
    dim: int
    buffers: dict[str, BandGradientBuffer]
    accumulated_micro_batches: int
    skipped_masked: int
    skipped_isolated: int

    def total_samples(self) -> int:
        return sum(buf.sample_count for buf in self.buffers.values())

    def total_weight(self) -> float:
        return sum(buf.weight_sum.value() for buf in self.buffers.values())


@dataclass(frozen=True)
class StepOutcome:
    recipe_ver: str
    step_count: int
    band_grad_norms: dict[str, float]
    clipped_bands: tuple[str, ...]
    band_sample_counts: dict[str, int]
    total_weight: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "recipe_ver": self.recipe_ver,
            "step_count": self.step_count,
            "band_grad_norms": dict(sorted(self.band_grad_norms.items())),
            "clipped_bands": list(self.clipped_bands),
            "band_sample_counts": dict(sorted(self.band_sample_counts.items())),
            "total_weight": self.total_weight,
        }
