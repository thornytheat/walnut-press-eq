from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Sequence

from ..kernel_intake.contracts import ChamberSlot, FEATURE_KEYS
from .contracts import FeatureScaleAxis, NutScalerProfile, ScaleAuditNotice, ScaledChamberVector

DEFAULT_SENTINELS: tuple[float, ...] = (-999.0, -888.0, -9999.0, 99999.0)


class OilStandardService:
    def __init__(
        self,
        sentinel_codes: Sequence[float] | None = None,
        sigma_floor: float = 1e-14,
        extreme_clip_z: float = 12.0,
    ) -> None:
        self._sentinel_codes = (
            self._load_default_sentinels()
            if sentinel_codes is None
            else tuple(float(v) for v in sentinel_codes)
        )
        self._sigma_floor = float(sigma_floor)
        self._extreme_clip_z = float(extreme_clip_z)

    def _load_default_sentinels(self) -> tuple[float, ...]:
        cfg_path = Path(__file__).resolve().parents[3] / "config" / "nut_moisture.json"
        if cfg_path.is_file():
            try:
                codes = json.loads(cfg_path.read_text(encoding="utf-8")).get("sentinel_codes")
                if isinstance(codes, list) and codes:
                    return tuple(float(v) for v in codes)
            except (OSError, ValueError, TypeError):
                pass
        return DEFAULT_SENTINELS

    @property
    def sentinel_codes(self) -> tuple[float, ...]:
        return self._sentinel_codes

    def is_missing_or_sentinel(
        self, value: float | None, sentinels: tuple[float, ...] | None = None
    ) -> bool:
        if value is None or not math.isfinite(value):
            return True
        codes = self._sentinel_codes if sentinels is None else sentinels
        return value in codes

    def compute_axis_statistics(
        self, name: str, raw_values: Sequence[float], sentinels: tuple[float, ...] | None = None
    ) -> FeatureScaleAxis:
        valid = [float(v) for v in raw_values if not self.is_missing_or_sentinel(v, sentinels)]
        sentinel_count = len(raw_values) - len(valid)
        if not valid:
            return FeatureScaleAxis(name, 0.0, 1.0, 0.0, 1.0, 0, 0, sentinel_count, True)

        ordered = sorted(valid)
        n = len(ordered)
        max_abs = max(abs(ordered[0]), abs(ordered[-1]))
        if max_abs == 0.0:
            return FeatureScaleAxis(name, 0.0, 1.0, 0.0, 1.0, 0, n, sentinel_count, True)

        _, exp = math.frexp(max_abs)
        norm_vals = [math.ldexp(v, -exp) for v in ordered]
        anchor = norm_vals[0]
        norm_mean = anchor + math.fsum(v - anchor for v in norm_vals) / n
        deviations = [v - norm_mean for v in norm_vals]
        dev_max = max(abs(d) for d in deviations)

        if dev_max == 0.0:
            norm_std = 0.0
        else:
            _, dev_exp = math.frexp(dev_max)
            sq_sum = math.fsum(math.ldexp(d, -dev_exp) ** 2 for d in deviations)
            norm_std = math.ldexp(math.sqrt(sq_sum / n), dev_exp)

        center = math.ldexp(norm_mean, exp)
        if (not math.isfinite(norm_std)) or norm_std <= self._sigma_floor:
            return FeatureScaleAxis(name, center, 1.0, norm_mean, 1.0, exp, n, sentinel_count, True)
        return FeatureScaleAxis(
            name, center, math.ldexp(norm_std, exp), norm_mean, norm_std, exp, n, sentinel_count, False
        )

    def fit_profile(self, slots: Sequence[ChamberSlot], recipe_ver: str) -> NutScalerProfile:
        active_slots = sorted((s for s in slots if s.active_press), key=lambda s: s.canonical_key)
        columns: list[list[float]] = [[] for _ in FEATURE_KEYS]
        for slot in active_slots:
            for idx, val in enumerate(slot.row.feature_tuple()):
                columns[idx].append(val)
        axes = tuple(
            self.compute_axis_statistics(name, columns[idx], self._sentinel_codes)
            for idx, name in enumerate(FEATURE_KEYS)
        )
        return NutScalerProfile(recipe_ver, axes, self._sentinel_codes, self._sigma_floor)

    def scale_single_value(
        self, value: float, axis: FeatureScaleAxis, sentinels: tuple[float, ...]
    ) -> tuple[float, bool]:
        if self.is_missing_or_sentinel(value, sentinels):
            return 0.0, False
        if axis.zero_variance or axis.norm_scale <= 0.0:
            return 0.0, True
        z_val = (math.ldexp(value, -axis.scale_exponent) - axis.norm_center) / axis.norm_scale
        if not math.isfinite(z_val):
            return 0.0, False
        return max(-self._extreme_clip_z, min(self._extreme_clip_z, z_val)), True

    def transform_slots(
        self, slots: Sequence[ChamberSlot], profile: NutScalerProfile
    ) -> list[ScaledChamberVector]:
        zero_var_dims = tuple(axis.name for axis in profile.axes if axis.zero_variance)
        vectors: list[ScaledChamberVector] = []
        for slot in slots:
            raw = slot.row.feature_tuple()
            pairs = [self.scale_single_value(v, ax, profile.sentinel_codes) for v, ax in zip(raw, profile.axes)]
            scaled_vals = tuple(p[0] for p in pairs)
            valid_flags = tuple(p[1] for p in pairs)
            vectors.append(
                ScaledChamberVector(
                    sample_uid=slot.row.sample_uid,
                    expeller_id=slot.row.expeller_id,
                    cultivar=slot.row.cultivar,
                    canonical_key=slot.canonical_key,
                    active_press=slot.active_press,
                    raw_features=raw,
                    scaled_features=scaled_vals,
                    valid_mask=valid_flags,
                    residual_oil_pct=slot.row.residual_oil_pct,
                    recipe_ver=profile.recipe_ver,
                    sentinel_hits=sum(1 for ok in valid_flags if not ok),
                    zero_var_dims=zero_var_dims,
                )
            )
        return vectors

    def audit_scaling(
        self, vectors: Sequence[ScaledChamberVector], profile: NutScalerProfile
    ) -> ScaleAuditNotice:
        active_vecs = [v for v in vectors if v.active_press]
        return ScaleAuditNotice(
            recipe_ver=profile.recipe_ver,
            total_vectors=len(vectors),
            active_vectors=len(active_vecs),
            sentinel_isolated_total=sum(v.sentinel_hits for v in active_vecs),
            zero_variance_columns=tuple(ax.name for ax in profile.axes if ax.zero_variance),
            extreme_exponent_columns={ax.name: ax.scale_exponent for ax in profile.axes if abs(ax.scale_exponent) >= 40},
        )
