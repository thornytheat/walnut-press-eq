from __future__ import annotations

import math
import unittest

from walnut_press_eq.kernel_intake import (
    KernelIntakeService,
    PressTelemetryRow,
    PressWindowSpec,
)


def _row(
    uid: str,
    expeller: str = "EX-01",
    epoch_ms: int = 1710000001000,
    zone: int = 1,
    seq: int = 0,
    cavity: bool = True,
    residual: float = 8.2,
) -> PressTelemetryRow:
    return PressTelemetryRow(
        sample_uid=uid,
        expeller_id=expeller,
        chamber_zone=zone,
        press_epoch_ms=epoch_ms,
        batch_seq=seq,
        cultivar="standard_yangbi",
        cavity_mask=cavity,
        moisture_pct=5.4,
        barrel_temp_c=90.0,
        auger_rpm=24.0,
        cake_gap_mm=1.25,
        feed_kg_hr=350.0,
        oil_content_pct=63.5,
        residual_oil_pct=residual,
    )


class TestKernelIntake(unittest.TestCase):
    def setUp(self) -> None:
        self.intake = KernelIntakeService()

    def test_window_clamping_half_open_boundary(self) -> None:
        window = PressWindowSpec(start_ms=1000, end_ms=2000)
        rows = [
            _row("U1", epoch_ms=999),
            _row("U2", epoch_ms=1000),
            _row("U3", epoch_ms=1999),
            _row("U4", epoch_ms=2000),
        ]
        slots, report = self.intake.ingest_rows(rows, window=window)
        self.assertEqual(report.total_rows, 4)
        self.assertEqual(report.window_clipped, 2)
        self.assertEqual(report.active_rows, 2)
        active_uids = [s.row.sample_uid for s in slots if s.active_press]
        self.assertEqual(active_uids, ["U2", "U3"])

    def test_cavity_padding_slots_strictly_masked(self) -> None:
        rows = [
            _row("REAL-1", epoch_ms=1000, cavity=True),
            _row("PAD-EMPTY", epoch_ms=1100, cavity=False, residual=0.0),
            _row("REAL-2", epoch_ms=1200, cavity=True),
            _row("PAD-PURGE", epoch_ms=1300, cavity=False, residual=0.0),
        ]
        slots, report = self.intake.ingest_rows(rows)
        self.assertEqual(report.cavity_masked, 2)
        self.assertEqual(report.active_rows, 2)
        masked_reasons = [s.drop_reason for s in slots if not s.active_press]
        self.assertEqual(masked_reasons, ["cavity_pad", "cavity_pad"])

    def test_canonical_key_order_independent_of_arrival(self) -> None:
        rows = [
            _row("S-03", expeller="EX-02", epoch_ms=2000, zone=2, seq=1),
            _row("S-01", expeller="EX-01", epoch_ms=1000, zone=1, seq=0),
            _row("S-02", expeller="EX-01", epoch_ms=2000, zone=1, seq=0),
            _row("S-04", expeller="EX-02", epoch_ms=2000, zone=2, seq=2),
        ]
        shuffled = self.intake.permute_rows(rows, seed=77)
        slots_orig, _ = self.intake.ingest_rows(rows)
        slots_shuf, _ = self.intake.ingest_rows(shuffled)
        self.assertEqual(
            [s.row.sample_uid for s in slots_orig],
            [s.row.sample_uid for s in slots_shuf],
        )
        self.assertEqual([s.row.sample_uid for s in slots_orig], ["S-01", "S-02", "S-03", "S-04"])

    def test_non_finite_target_and_duplicate_uid_isolation(self) -> None:
        rows = [
            _row("DUP-1", epoch_ms=1000, residual=8.1),
            _row("DUP-1", epoch_ms=1000, residual=8.1),
            _row("BAD-NAN", epoch_ms=1100, residual=math.nan),
            _row("BAD-INF", epoch_ms=1200, residual=math.inf),
        ]
        slots, report = self.intake.ingest_rows(rows)
        self.assertEqual(report.duplicate_skipped, 1)
        self.assertEqual(report.target_rejected, 2)
        self.assertEqual(report.active_rows, 1)
        self.assertEqual(len(slots), 3)

    def test_micro_batch_slicing_and_report_counts(self) -> None:
        rows = [_row(f"R-{i}", epoch_ms=1000 + i * 10, cavity=(i != 3)) for i in range(7)]
        slots, base = self.intake.ingest_rows(rows)
        batches = self.intake.slice_micro_batches(slots, micro_batch_size=3, batch_id="B-1")
        report = self.intake.build_split_report(base, batches)
        self.assertEqual(report.micro_batch_count, 3)
        self.assertEqual([len(b.slots) for b in batches], [3, 3, 1])
        self.assertEqual(sum(b.active_count for b in batches), 6)
        self.assertEqual(sum(b.masked_count for b in batches), 1)

    def test_partition_by_expeller_creates_disjoint_shards(self) -> None:
        rows = [
            _row("A1", expeller="EX-01", epoch_ms=1000),
            _row("B1", expeller="EX-02", epoch_ms=1005),
            _row("C1", expeller="EX-03", epoch_ms=1010),
            _row("A2", expeller="EX-01", epoch_ms=1015),
        ]
        slots, _ = self.intake.ingest_rows(rows)
        shards = self.intake.partition_by_expeller(slots, batch_id="B-SHARD", micro_batch_size=2)
        self.assertEqual(sorted(shards.keys()), ["SHARD-EX-01", "SHARD-EX-02", "SHARD-EX-03"])
        self.assertEqual(shards["SHARD-EX-01"][0].active_count, 2)
        self.assertEqual(shards["SHARD-EX-02"][0].active_count, 1)
        self.assertEqual(shards["SHARD-EX-03"][0].active_count, 1)

    def test_invalid_window_and_batch_size_raise(self) -> None:
        with self.assertRaises(ValueError):
            PressWindowSpec(start_ms=5000, end_ms=5000)
        slots, _ = self.intake.ingest_rows([_row("X1")])
        with self.assertRaises(ValueError):
            self.intake.slice_micro_batches(slots, micro_batch_size=0, batch_id="B-ERR")


if __name__ == "__main__":
    unittest.main()
