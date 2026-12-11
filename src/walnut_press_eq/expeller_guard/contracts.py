from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ExpellerEnvelope:
    expeller_id: str
    barrel_temp_min_c: float
    barrel_temp_max_c: float
    auger_rpm_min: float
    auger_rpm_max: float
    cake_gap_min_mm: float
    cake_gap_max_mm: float
    rated_feed_kg_hr: float


@dataclass(frozen=True)
class CultivarEnvelope:
    cultivar: str
    typical_oil_pct: float
    moisture_min_pct: float
    moisture_max_pct: float
    long_tail_preserved: bool
    max_expected_cake_oil_pct: float


@dataclass(frozen=True)
class ChamberFaultFlag:
    code: str
    severity: str
    detail: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


@dataclass(frozen=True)
class GuardVerdict:
    sample_uid: str
    expeller_id: str
    cultivar: str
    status: str
    weight: float
    long_tail_preserved: bool
    flags: tuple[ChamberFaultFlag, ...]

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["flags"] = [flag.to_dict() for flag in self.flags]
        return data


@dataclass(frozen=True)
class ShardWeightDecision:
    shard_id: str
    total_count: int
    accepted_count: int
    downweighted_count: int
    isolated_count: int
    masked_count: int
    long_tail_preserved_count: int
    mean_active_weight: float
    quarantine_recommended: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
