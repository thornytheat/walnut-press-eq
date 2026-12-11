from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Sequence

from ..oil_standard.contracts import ScaledChamberVector
from .contracts import (
    ChamberFaultFlag,
    CultivarEnvelope,
    ExpellerEnvelope,
    GuardVerdict,
    ShardWeightDecision,
)

DEFAULT_PHYSICAL_OIL_BOUNDS: tuple[float, float] = (1.5, 28.0)


class ExpellerGuardService:
    def __init__(
        self,
        expeller_envelopes: dict[str, ExpellerEnvelope] | None = None,
        cultivar_envelopes: dict[str, CultivarEnvelope] | None = None,
        physical_oil_bounds: tuple[float, float] | None = None,
        quarantine_isolation_ratio: float = 0.5,
    ) -> None:
        loaded_exp, loaded_bounds = self._load_expeller_config()
        self._expellers = loaded_exp if expeller_envelopes is None else dict(expeller_envelopes)
        self._cultivars = self._load_cultivar_config() if cultivar_envelopes is None else dict(cultivar_envelopes)
        self._physical_bounds = loaded_bounds if physical_oil_bounds is None else physical_oil_bounds
        self._quarantine_ratio = float(quarantine_isolation_ratio)

    def _load_expeller_config(self) -> tuple[dict[str, ExpellerEnvelope], tuple[float, float]]:
        cfg_path = Path(__file__).resolve().parents[3] / "config" / "expeller_lines.json"
        envelopes: dict[str, ExpellerEnvelope] = {}
        bounds = DEFAULT_PHYSICAL_OIL_BOUNDS
        if cfg_path.is_file():
            try:
                data = json.loads(cfg_path.read_text(encoding="utf-8"))
                raw_bounds = data.get("physical_residual_oil_bounds_pct")
                if isinstance(raw_bounds, list) and len(raw_bounds) == 2:
                    bounds = (float(raw_bounds[0]), float(raw_bounds[1]))
                for item in data.get("expellers", []):
                    env = ExpellerEnvelope(
                        str(item["expeller_id"]),
                        float(item["barrel_temp_min_c"]),
                        float(item["barrel_temp_max_c"]),
                        float(item["auger_rpm_min"]),
                        float(item["auger_rpm_max"]),
                        float(item["cake_gap_min_mm"]),
                        float(item["cake_gap_max_mm"]),
                        float(item["rated_feed_kg_hr"]),
                    )
                    envelopes[env.expeller_id] = env
            except (OSError, ValueError, KeyError, TypeError):
                pass
        return envelopes, bounds

    def _load_cultivar_config(self) -> dict[str, CultivarEnvelope]:
        cfg_path = Path(__file__).resolve().parents[3] / "config" / "nut_moisture.json"
        envelopes: dict[str, CultivarEnvelope] = {}
        if cfg_path.is_file():
            try:
                data = json.loads(cfg_path.read_text(encoding="utf-8"))
                for name, item in data.get("cultivars", {}).items():
                    band = item.get("moisture_band_pct", [3.5, 9.5])
                    envelopes[str(name)] = CultivarEnvelope(
                        str(name),
                        float(item.get("typical_oil_pct", 63.0)),
                        float(band[0]),
                        float(band[1]),
                        bool(item.get("long_tail_preserved", False)),
                        float(item.get("max_expected_cake_oil_pct", 13.0)),
                    )
            except (OSError, ValueError, KeyError, TypeError):
                pass
        return envelopes

    def _expeller_for(self, expeller_id: str) -> ExpellerEnvelope:
        return self._expellers.get(
            expeller_id, ExpellerEnvelope(expeller_id, 20.0, 150.0, 6.0, 48.0, 0.4, 4.0, 450.0)
        )

    def _cultivar_for(self, cultivar: str) -> CultivarEnvelope:
        return self._cultivars.get(
            cultivar, CultivarEnvelope(cultivar, 63.0, 3.5, 9.5, False, 13.0)
        )

    def evaluate_vector(self, vector: ScaledChamberVector) -> GuardVerdict:
        if not vector.active_press:
            flag = ChamberFaultFlag("cavity_masked", "info", "empty or padded chamber slot")
            return GuardVerdict(vector.sample_uid, vector.expeller_id, vector.cultivar, "masked", 0.0, False, (flag,))

        moisture, barrel_temp, auger_rpm, cake_gap, feed_rate, oil_content = vector.raw_features
        valid = vector.valid_mask
        exp_env = self._expeller_for(vector.expeller_id)
        cult_env = self._cultivar_for(vector.cultivar)
        flags: list[ChamberFaultFlag] = []
        hard_fault = False
        weight = 1.0

        low_oil, high_oil = self._physical_bounds
        if (not math.isfinite(vector.residual_oil_pct)) or not (low_oil <= vector.residual_oil_pct <= high_oil):
            hard_fault = True
            flags.append(ChamberFaultFlag("residual_oil_out_of_bounds", "hard", f"cake oil {vector.residual_oil_pct:.3f}%"))

        if valid[1] and (barrel_temp < 10.0 or barrel_temp > 175.0):
            hard_fault = True
            flags.append(ChamberFaultFlag("thermocouple_fly_point", "hard", f"barrel temp {barrel_temp:.2f}C"))
        elif valid[1] and (barrel_temp < exp_env.barrel_temp_min_c or barrel_temp > exp_env.barrel_temp_max_c):
            weight *= 0.55
            flags.append(ChamberFaultFlag("thermal_drift", "soft", f"barrel temp {barrel_temp:.2f}C outside nominal"))

        if valid[2] and valid[4] and auger_rpm <= 1.0 and feed_rate > 80.0:
            hard_fault = True
            flags.append(ChamberFaultFlag("auger_chamber_jam", "hard", f"stalled {auger_rpm:.2f} rpm at {feed_rate:.1f} kg/hr"))

        if valid[3] and (cake_gap <= 0.05 or cake_gap > 8.0):
            hard_fault = True
            flags.append(ChamberFaultFlag("cake_gap_fault", "hard", f"cake gap {cake_gap:.3f} mm invalid"))

        if vector.sentinel_hits >= 4:
            hard_fault = True
            flags.append(ChamberFaultFlag("sensor_bus_loss", "hard", f"{vector.sentinel_hits} missing channels"))
        elif vector.sentinel_hits >= 2:
            weight *= 0.65
            flags.append(ChamberFaultFlag("partial_sentinel_degradation", "soft", f"{vector.sentinel_hits} missing channels"))

        is_high_oil_thin = cult_env.long_tail_preserved or (valid[5] and oil_content >= 68.0)
        long_tail_kept = False
        if not hard_fault:
            if vector.residual_oil_pct > 13.0:
                if is_high_oil_thin and vector.residual_oil_pct <= max(cult_env.max_expected_cake_oil_pct, 18.5):
                    long_tail_kept = True
                    flags.append(ChamberFaultFlag("high_oil_thin_shell_preserved", "info", f"{vector.cultivar} {vector.residual_oil_pct:.2f}%"))
                elif vector.residual_oil_pct > cult_env.max_expected_cake_oil_pct:
                    weight *= 0.6
                    flags.append(ChamberFaultFlag("elevated_cake_oil_drift", "soft", f"cake oil {vector.residual_oil_pct:.2f}% high"))
            elif is_high_oil_thin and valid[0] and moisture < cult_env.moisture_min_pct + 1.0:
                long_tail_kept = True

        if hard_fault:
            return GuardVerdict(vector.sample_uid, vector.expeller_id, vector.cultivar, "isolated", 0.0, False, tuple(flags))

        status = "accepted" if weight >= 0.999999 else "downweighted"
        return GuardVerdict(vector.sample_uid, vector.expeller_id, vector.cultivar, status, weight, long_tail_kept, tuple(flags))

    def evaluate_shard(
        self, shard_id: str, vectors: Sequence[ScaledChamberVector]
    ) -> tuple[list[GuardVerdict], ShardWeightDecision]:
        verdicts = [self.evaluate_vector(vec) for vec in vectors]
        accepted = sum(1 for v in verdicts if v.status == "accepted")
        downweighted = sum(1 for v in verdicts if v.status == "downweighted")
        isolated = sum(1 for v in verdicts if v.status == "isolated")
        masked = sum(1 for v in verdicts if v.status == "masked")
        long_tail = sum(1 for v in verdicts if v.long_tail_preserved)
        non_masked = len(verdicts) - masked
        active_weights = [v.weight for v in verdicts if v.status in ("accepted", "downweighted")]
        mean_w = math.fsum(active_weights) / len(active_weights) if active_weights else 0.0
        quarantine = non_masked > 0 and (isolated / non_masked) >= self._quarantine_ratio
        decision = ShardWeightDecision(
            shard_id, len(verdicts), accepted, downweighted, isolated, masked, long_tail, mean_w, quarantine
        )
        return verdicts, decision
