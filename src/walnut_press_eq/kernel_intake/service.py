from __future__ import annotations

import math
import random
from dataclasses import replace
from typing import Any, Iterable, Sequence

from .contracts import (
    ChamberSlot,
    IntakeSplitReport,
    PressMicroBatch,
    PressTelemetryRow,
    PressWindowSpec,
)


class KernelIntakeService:
    def __init__(self, allow_duplicate_uid: bool = False) -> None:
        self._allow_duplicate_uid = allow_duplicate_uid

    def coerce_row(self, item: PressTelemetryRow | dict[str, Any]) -> PressTelemetryRow:
        if isinstance(item, PressTelemetryRow):
            return item
        if isinstance(item, dict):
            return PressTelemetryRow.from_dict(item)
        raise TypeError(f"unsupported telemetry record type: {type(item).__name__}")

    def ingest_rows(
        self,
        raw_rows: Iterable[PressTelemetryRow | dict[str, Any]],
        window: PressWindowSpec | None = None,
    ) -> tuple[list[ChamberSlot], IntakeSplitReport]:
        parsed = [self.coerce_row(item) for item in raw_rows]
        ordered = sorted(parsed, key=lambda r: r.canonical_key())
        seen_uids: set[str] = set()
        slots: list[ChamberSlot] = []
        window_clipped = cavity_masked = target_rejected = duplicate_skipped = active_rows = 0
        expeller_counts: dict[str, int] = {}

        for row in ordered:
            if not self._allow_duplicate_uid and row.sample_uid in seen_uids:
                duplicate_skipped += 1
                continue
            seen_uids.add(row.sample_uid)

            reason = ""
            if window is not None and not window.contains(row.press_epoch_ms):
                window_clipped += 1
                reason = "out_of_window"
            elif not row.cavity_mask:
                cavity_masked += 1
                reason = "cavity_pad"
            elif not math.isfinite(row.residual_oil_pct):
                target_rejected += 1
                reason = "non_finite_target"

            active = reason == ""
            if active:
                active_rows += 1
                expeller_counts[row.expeller_id] = expeller_counts.get(row.expeller_id, 0) + 1
            slots.append(ChamberSlot(len(slots), row, active, reason, row.canonical_key()))

        report = IntakeSplitReport(
            total_rows=len(parsed),
            window_clipped=window_clipped,
            cavity_masked=cavity_masked,
            target_rejected=target_rejected,
            duplicate_skipped=duplicate_skipped,
            active_rows=active_rows,
            micro_batch_count=0,
            expeller_counts=dict(sorted(expeller_counts.items())),
        )
        return slots, report

    def slice_micro_batches(
        self,
        slots: Sequence[ChamberSlot],
        micro_batch_size: int,
        batch_id: str,
        shard_id: str = "SHARD-ALL",
        canonicalize: bool = True,
    ) -> list[PressMicroBatch]:
        if micro_batch_size <= 0:
            raise ValueError("micro_batch_size must be a positive integer")
        working = sorted(slots, key=lambda s: s.canonical_key) if canonicalize else list(slots)
        batches: list[PressMicroBatch] = []
        for idx in range(0, len(working), micro_batch_size):
            chunk = tuple(working[idx : idx + micro_batch_size])
            active_count = sum(1 for item in chunk if item.active_press)
            batches.append(
                PressMicroBatch(batch_id, shard_id, len(batches), chunk, active_count, len(chunk) - active_count)
            )
        return batches

    def partition_by_expeller(
        self,
        slots: Sequence[ChamberSlot],
        batch_id: str,
        micro_batch_size: int | None = None,
    ) -> dict[str, list[PressMicroBatch]]:
        grouped: dict[str, list[ChamberSlot]] = {}
        for slot in sorted(slots, key=lambda s: s.canonical_key):
            grouped.setdefault(slot.row.expeller_id, []).append(slot)
        result: dict[str, list[PressMicroBatch]] = {}
        for expeller_id in sorted(grouped):
            exp_slots = grouped[expeller_id]
            step = max(1, len(exp_slots) if micro_batch_size is None else micro_batch_size)
            shard_id = f"SHARD-{expeller_id}"
            result[shard_id] = self.slice_micro_batches(exp_slots, step, batch_id, shard_id, True)
        return result

    def permute_rows(self, rows: Sequence[PressTelemetryRow], seed: int = 1409) -> list[PressTelemetryRow]:
        copied = list(rows)
        random.Random(seed).shuffle(copied)
        return copied

    def build_split_report(
        self, base_report: IntakeSplitReport, micro_batches: Sequence[PressMicroBatch]
    ) -> IntakeSplitReport:
        return replace(base_report, micro_batch_count=len(micro_batches))
