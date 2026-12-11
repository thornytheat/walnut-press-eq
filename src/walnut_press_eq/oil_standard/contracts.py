from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class FeatureScaleAxis:
    name: str
    center: float
    scale: float
    norm_center: float
    norm_scale: float
    scale_exponent: int
    valid_count: int
    sentinel_count: int
    zero_variance: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> FeatureScaleAxis:
        return cls(
            name=str(payload["name"]),
            center=float(payload["center"]),
            scale=float(payload["scale"]),
            norm_center=float(payload["norm_center"]),
            norm_scale=float(payload["norm_scale"]),
            scale_exponent=int(payload["scale_exponent"]),
            valid_count=int(payload["valid_count"]),
            sentinel_count=int(payload["sentinel_count"]),
            zero_variance=bool(payload["zero_variance"]),
        )


@dataclass(frozen=True)
class NutScalerProfile:
    recipe_ver: str
    axes: tuple[FeatureScaleAxis, ...]
    sentinel_codes: tuple[float, ...]
    sigma_floor: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "recipe_ver": self.recipe_ver,
            "axes": [axis.to_dict() for axis in self.axes],
            "sentinel_codes": list(self.sentinel_codes),
            "sigma_floor": self.sigma_floor,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> NutScalerProfile:
        return cls(
            recipe_ver=str(payload["recipe_ver"]),
            axes=tuple(FeatureScaleAxis.from_dict(item) for item in payload["axes"]),
            sentinel_codes=tuple(float(v) for v in payload["sentinel_codes"]),
            sigma_floor=float(payload.get("sigma_floor", 1e-14)),
        )


@dataclass(frozen=True)
class ScaledChamberVector:
    sample_uid: str
    expeller_id: str
    cultivar: str
    canonical_key: tuple[int, str, int, int, str]
    active_press: bool
    raw_features: tuple[float, ...]
    scaled_features: tuple[float, ...]
    valid_mask: tuple[bool, ...]
    residual_oil_pct: float
    recipe_ver: str
    sentinel_hits: int
    zero_var_dims: tuple[str, ...]


@dataclass(frozen=True)
class ScaleAuditNotice:
    recipe_ver: str
    total_vectors: int
    active_vectors: int
    sentinel_isolated_total: int
    zero_variance_columns: tuple[str, ...]
    extreme_exponent_columns: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["zero_variance_columns"] = list(self.zero_variance_columns)
        return data
