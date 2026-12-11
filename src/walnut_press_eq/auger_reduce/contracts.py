from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class CompPair:
    hi: float
    lo: float = 0.0

    def value(self) -> float:
        return self.hi + self.lo

    def to_list(self) -> list[float]:
        return [self.hi, self.lo]

    @classmethod
    def from_list(cls, items: list[float] | tuple[float, float]) -> CompPair:
        return cls(float(items[0]), float(items[1]))


@dataclass(frozen=True)
class ShardMomentPack:
    shard_id: str
    recipe_ver: str
    dim: int
    active_count: int
    masked_count: int
    isolated_count: int
    weight_sum: CompPair
    x_anchor: tuple[float, ...]
    x_m1: tuple[CompPair, ...]
    x_m2: tuple[CompPair, ...]
    y_anchor: float
    y_m1: CompPair
    y_m2: CompPair
    xy_cross: tuple[CompPair, ...]

    def is_empty(self) -> bool:
        return self.active_count == 0 or self.weight_sum.value() <= 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "shard_id": self.shard_id,
            "recipe_ver": self.recipe_ver,
            "dim": self.dim,
            "active_count": self.active_count,
            "masked_count": self.masked_count,
            "isolated_count": self.isolated_count,
            "weight_sum": self.weight_sum.to_list(),
            "x_anchor": list(self.x_anchor),
            "x_m1": [p.to_list() for p in self.x_m1],
            "x_m2": [p.to_list() for p in self.x_m2],
            "y_anchor": self.y_anchor,
            "y_m1": self.y_m1.to_list(),
            "y_m2": self.y_m2.to_list(),
            "xy_cross": [p.to_list() for p in self.xy_cross],
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ShardMomentPack:
        return cls(
            str(payload["shard_id"]),
            str(payload["recipe_ver"]),
            int(payload["dim"]),
            int(payload["active_count"]),
            int(payload["masked_count"]),
            int(payload["isolated_count"]),
            CompPair.from_list(payload["weight_sum"]),
            tuple(float(v) for v in payload["x_anchor"]),
            tuple(CompPair.from_list(i) for i in payload["x_m1"]),
            tuple(CompPair.from_list(i) for i in payload["x_m2"]),
            float(payload["y_anchor"]),
            CompPair.from_list(payload["y_m1"]),
            CompPair.from_list(payload["y_m2"]),
            tuple(CompPair.from_list(i) for i in payload["xy_cross"]),
        )


@dataclass(frozen=True)
class ReducedPressSummary:
    shard_id: str
    recipe_ver: str
    active_count: int
    masked_count: int
    isolated_count: int
    total_weight: float
    feature_means: tuple[float, ...]
    feature_variances: tuple[float, ...]
    target_mean: float
    target_variance: float
    feature_target_cov: tuple[float, ...]

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["feature_means"] = list(self.feature_means)
        data["feature_variances"] = list(self.feature_variances)
        data["feature_target_cov"] = list(self.feature_target_cov)
        return data


@dataclass(frozen=True)
class ScalarSeriesSummary:
    count: int
    total_weight: float
    anchor: float
    mean: float
    variance: float
    std: float
