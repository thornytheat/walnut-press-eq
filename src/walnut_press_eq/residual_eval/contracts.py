from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ResidualAuditReport:
    recipe_ver: str
    valid_count: int
    masked_count: int
    isolated_count: int
    total_weight: float
    pre_mae: float
    post_mae: float
    pre_rmse: float
    post_rmse: float
    pre_max_abs_err: float
    post_max_abs_err: float
    post_weighted_bias: float
    rmse_improved: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ModeOutcome:
    mode_name: str
    active_count: int
    total_weight: float
    target_mean: float
    target_variance: float
    feature_means: tuple[float, ...]
    feature_variances: tuple[float, ...]
    band_weights: dict[str, tuple[float, ...]]
    band_biases: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode_name": self.mode_name,
            "active_count": self.active_count,
            "total_weight": self.total_weight,
            "target_mean": self.target_mean,
            "target_variance": self.target_variance,
            "feature_means": list(self.feature_means),
            "feature_variances": list(self.feature_variances),
            "band_weights": {k: list(v) for k, v in sorted(self.band_weights.items())},
            "band_biases": dict(sorted(self.band_biases.items())),
        }


@dataclass(frozen=True)
class FiveStateParityReport:
    recipe_ver: str
    passed: bool
    tolerance: float
    max_mean_diff: float
    max_var_diff: float
    max_weight_diff: float
    max_bias_diff: float
    mode_names: tuple[str, ...]
    modes: dict[str, ModeOutcome]

    def to_dict(self) -> dict[str, Any]:
        return {
            "recipe_ver": self.recipe_ver,
            "passed": self.passed,
            "tolerance": self.tolerance,
            "max_mean_diff": self.max_mean_diff,
            "max_var_diff": self.max_var_diff,
            "max_weight_diff": self.max_weight_diff,
            "max_bias_diff": self.max_bias_diff,
            "mode_names": list(self.mode_names),
            "modes": {k: v.to_dict() for k, v in sorted(self.modes.items())},
        }


@dataclass(frozen=True)
class BenchmarkMetrics:
    runs: int
    pack_size: int
    total_records: int
    elapsed_ms: float
    throughput_records_per_sec: float
    p50_ms: float
    p95_ms: float
    peak_kb: float
    linear_scaling_ratio: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "runs": self.runs,
            "pack_size": self.pack_size,
            "total_records": self.total_records,
            "elapsed_ms": round(self.elapsed_ms, 4),
            "throughput_records_per_sec": round(self.throughput_records_per_sec, 2),
            "p50_ms": round(self.p50_ms, 4),
            "p95_ms": round(self.p95_ms, 4),
            "peak_kb": round(self.peak_kb, 2),
            "linear_scaling_ratio": round(self.linear_scaling_ratio, 4),
        }
