from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

FEATURE_KEYS: tuple[str, ...] = (
    "moisture_pct",
    "barrel_temp_c",
    "auger_rpm",
    "cake_gap_mm",
    "feed_kg_hr",
    "oil_content_pct",
)


@dataclass(frozen=True)
class PressWindowSpec:
    start_ms: int
    end_ms: int

    def __post_init__(self) -> None:
        if self.end_ms <= self.start_ms:
            raise ValueError(f"end_ms ({self.end_ms}) must exceed start_ms ({self.start_ms})")

    def contains(self, epoch_ms: int) -> bool:
        return self.start_ms <= epoch_ms < self.end_ms

    def to_dict(self) -> dict[str, int]:
        return {"start_ms": self.start_ms, "end_ms": self.end_ms}


@dataclass(frozen=True)
class PressTelemetryRow:
    sample_uid: str
    expeller_id: str
    chamber_zone: int
    press_epoch_ms: int
    batch_seq: int
    cultivar: str
    cavity_mask: bool
    moisture_pct: float
    barrel_temp_c: float
    auger_rpm: float
    cake_gap_mm: float
    feed_kg_hr: float
    oil_content_pct: float
    residual_oil_pct: float

    def canonical_key(self) -> tuple[int, str, int, int, str]:
        return (self.press_epoch_ms, self.expeller_id, self.chamber_zone, self.batch_seq, self.sample_uid)

    def feature_tuple(self) -> tuple[float, ...]:
        return (
            self.moisture_pct,
            self.barrel_temp_c,
            self.auger_rpm,
            self.cake_gap_mm,
            self.feed_kg_hr,
            self.oil_content_pct,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> PressTelemetryRow:
        return cls(
            sample_uid=str(payload["sample_uid"]),
            expeller_id=str(payload["expeller_id"]),
            chamber_zone=int(payload.get("chamber_zone", 1)),
            press_epoch_ms=int(payload["press_epoch_ms"]),
            batch_seq=int(payload.get("batch_seq", 0)),
            cultivar=str(payload.get("cultivar", "standard_yangbi")),
            cavity_mask=bool(payload.get("cavity_mask", True)),
            moisture_pct=float(payload["moisture_pct"]),
            barrel_temp_c=float(payload["barrel_temp_c"]),
            auger_rpm=float(payload["auger_rpm"]),
            cake_gap_mm=float(payload["cake_gap_mm"]),
            feed_kg_hr=float(payload["feed_kg_hr"]),
            oil_content_pct=float(payload["oil_content_pct"]),
            residual_oil_pct=float(payload["residual_oil_pct"]),
        )


@dataclass(frozen=True)
class ChamberSlot:
    slot_index: int
    row: PressTelemetryRow
    active_press: bool
    drop_reason: str
    canonical_key: tuple[int, str, int, int, str]


@dataclass(frozen=True)
class PressMicroBatch:
    batch_id: str
    shard_id: str
    micro_index: int
    slots: tuple[ChamberSlot, ...]
    active_count: int
    masked_count: int


@dataclass(frozen=True)
class IntakeSplitReport:
    total_rows: int
    window_clipped: int
    cavity_masked: int
    target_rejected: int
    duplicate_skipped: int
    active_rows: int
    micro_batch_count: int
    expeller_counts: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
