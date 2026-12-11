from __future__ import annotations

from fractions import Fraction
import math
import unittest

from walnut_press_eq.auger_reduce import AugerReduceService, ShardMomentPack
from walnut_press_eq.expeller_guard import ExpellerGuardService
from walnut_press_eq.kernel_intake import KernelIntakeService, PressTelemetryRow
from walnut_press_eq.oil_standard import OilStandardService


def _sample_rows() -> list[PressTelemetryRow]:
    base_ms = 1711000000000
    specs = [
        ("R-01", "EX-01", 1, True, 4.9, 86.0, 22.0, 1.15, 330.0, 63.0, 8.10),
        ("R-02", "EX-01", 2, True, 5.5, 91.0, 24.5, 1.30, 355.0, 63.8, 8.55),
        ("R-03", "EX-02", 1, True, 4.3, 84.0, 21.0, 1.48, 390.0, 70.8, 14.80),
        ("R-04", "EX-02", 2, False, 5.0, 80.0, 20.0, 1.20, 0.0, 63.0, 1.90),
        ("R-05", "EX-03", 1, True, 6.2, 95.0, 26.5, 1.10, 410.0, 61.5, 7.60),
        ("R-06", "EX-03", 2, True, 4.6, 88.0, 23.0, 1.40, 380.0, 69.5, 13.90),
    ]
    return [
        PressTelemetryRow(
            sample_uid=s[0],
            expeller_id=s[1],
            chamber_zone=s[2],
            press_epoch_ms=base_ms + idx * 1000,
            batch_seq=idx,
            cultivar="yunnan_thin" if s[9] >= 68.0 else "standard_yangbi",
            cavity_mask=s[3],
            moisture_pct=s[4],
            barrel_temp_c=s[5],
            auger_rpm=s[6],
            cake_gap_mm=s[7],
            feed_kg_hr=s[8],
            oil_content_pct=s[9],
            residual_oil_pct=s[10],
        )
        for idx, s in enumerate(specs)
    ]


class TestAugerReduce(unittest.TestCase):
    def setUp(self) -> None:
        self.intake = KernelIntakeService()
        self.standard = OilStandardService()
        self.guard = ExpellerGuardService()
        self.reducer = AugerReduceService()

    def test_high_offset_1e9_plus_delta_avoids_cancellation(self) -> None:
        unit_shifted = [1.0e9 + float(k) for k in (1, 2, 3, 4, 5)]
        unit_summary = self.reducer.reduce_scalar_series(unit_shifted)
        self.assertAlmostEqual(unit_summary.mean, 1.0e9 + 3.0, places=9)
        self.assertAlmostEqual(unit_summary.variance, 2.0, places=12)
        self.assertAlmostEqual(unit_summary.std, math.sqrt(2.0), places=12)

        fine_shifted = [1.0e9 + d for d in (0.001, 0.002, 0.003, 0.004, 0.005)]
        exact_vals = [Fraction(v) for v in fine_shifted]
        exact_mean = sum(exact_vals) / len(exact_vals)
        exact_var = float(sum((v - exact_mean) ** 2 for v in exact_vals) / len(exact_vals))
        fine_summary = self.reducer.reduce_scalar_series(fine_shifted)
        self.assertAlmostEqual(fine_summary.variance, exact_var, places=15)
        self.assertGreater(fine_summary.variance, 1.99e-6)

    def test_high_offset_shard_merge_matches_single_pass(self) -> None:
        base_rows = _sample_rows()
        offset_rows = [
            PressTelemetryRow(
                sample_uid=r.sample_uid,
                expeller_id=r.expeller_id,
                chamber_zone=r.chamber_zone,
                press_epoch_ms=r.press_epoch_ms,
                batch_seq=r.batch_seq,
                cultivar=r.cultivar,
                cavity_mask=r.cavity_mask,
                moisture_pct=r.moisture_pct,
                barrel_temp_c=r.barrel_temp_c,
                auger_rpm=r.auger_rpm,
                cake_gap_mm=r.cake_gap_mm,
                feed_kg_hr=1.0e9 + (idx + 1) * 0.0025,
                oil_content_pct=r.oil_content_pct,
                residual_oil_pct=r.residual_oil_pct,
            )
            for idx, r in enumerate(base_rows)
        ]
        slots, _ = self.intake.ingest_rows(offset_rows)
        profile = self.standard.fit_profile(slots, "v-off")
        vecs = self.standard.transform_slots(slots, profile)
        verdicts, _ = self.guard.evaluate_shard("ALL", vecs)

        full_pack = self.reducer.reduce_vectors(
            vecs, verdicts, "FULL", "v-off", use_raw_features=True
        )
        full_sum = self.reducer.finalize_summary(full_pack)

        unit_packs = [
            self.reducer.reduce_vectors(
                [v], [g], f"U-{i}", "v-off", use_raw_features=True
            )
            for i, (v, g) in enumerate(zip(vecs, verdicts))
        ]
        merged = self.reducer.merge_many(list(reversed(unit_packs)), "v-off", "MERGED")
        merged_sum = self.reducer.finalize_summary(merged)

        self.assertAlmostEqual(full_sum.feature_means[4], merged_sum.feature_means[4], places=10)
        self.assertAlmostEqual(
            full_sum.feature_variances[4], merged_sum.feature_variances[4], places=12
        )
        self.assertGreater(merged_sum.feature_variances[4], 0.0)

    def test_cavity_mask_excluded_from_denominator_and_mean(self) -> None:
        rows = _sample_rows()
        slots, _ = self.intake.ingest_rows(rows)
        profile = self.standard.fit_profile(slots, "v-mask")
        vecs = self.standard.transform_slots(slots, profile)
        verdicts, _ = self.guard.evaluate_shard("ALL", vecs)
        pack = self.reducer.reduce_vectors(vecs, verdicts, "S1", "v-mask")
        summary = self.reducer.finalize_summary(pack)

        real_targets = [r.residual_oil_pct for r in rows if r.cavity_mask]
        expected_mean = math.fsum(real_targets) / len(real_targets)
        self.assertEqual(summary.active_count, 5)
        self.assertEqual(summary.masked_count, 1)
        self.assertAlmostEqual(summary.target_mean, expected_mean, places=12)

    def test_single_micro_full_shuffled_sharded_reduction_parity(self) -> None:
        rows = _sample_rows()
        slots, _ = self.intake.ingest_rows(rows)
        profile = self.standard.fit_profile(slots, "v-eq")
        vecs = self.standard.transform_slots(slots, profile)
        verdicts, _ = self.guard.evaluate_shard("ALL", vecs)

        full_sum = self.reducer.finalize_summary(
            self.reducer.reduce_vectors(vecs, verdicts, "FULL", "v-eq")
        )
        single_packs = [
            self.reducer.reduce_vectors([v], [g], f"ONE-{i}", "v-eq")
            for i, (v, g) in enumerate(zip(vecs, verdicts))
        ]
        single_sum = self.reducer.finalize_summary(
            self.reducer.merge_many(single_packs, "v-eq", "ONE-M")
        )
        shuf_rows = self.intake.permute_rows(rows, seed=99)
        shuf_slots, _ = self.intake.ingest_rows(shuf_rows)
        shuf_vecs = self.standard.transform_slots(shuf_slots, profile)
        shuf_verdicts, _ = self.guard.evaluate_shard("SHUF", shuf_vecs)
        shuf_sum = self.reducer.finalize_summary(
            self.reducer.reduce_vectors(shuf_vecs, shuf_verdicts, "SHUF", "v-eq")
        )

        for candidate in (single_sum, shuf_sum):
            self.assertAlmostEqual(candidate.target_mean, full_sum.target_mean, places=12)
            self.assertAlmostEqual(candidate.target_variance, full_sum.target_variance, places=12)
            for a, b in zip(candidate.feature_means, full_sum.feature_means):
                self.assertAlmostEqual(a, b, places=12)
            for a, b in zip(candidate.feature_variances, full_sum.feature_variances):
                self.assertAlmostEqual(a, b, places=12)

    def test_empty_pack_merge_identity(self) -> None:
        rows = _sample_rows()
        slots, _ = self.intake.ingest_rows(rows)
        profile = self.standard.fit_profile(slots, "v-id")
        vecs = self.standard.transform_slots(slots, profile)
        verdicts, _ = self.guard.evaluate_shard("S1", vecs)
        non_empty = self.reducer.reduce_vectors(vecs, verdicts, "S1", "v-id")
        empty = self.reducer.empty_pack("EMPTY", "v-id", dim=6)

        m_left = self.reducer.finalize_summary(self.reducer.merge_packs(empty, non_empty))
        m_right = self.reducer.finalize_summary(self.reducer.merge_packs(non_empty, empty))
        base = self.reducer.finalize_summary(non_empty)
        self.assertAlmostEqual(m_left.target_mean, base.target_mean, places=12)
        self.assertAlmostEqual(m_right.target_variance, base.target_variance, places=12)

    def test_pack_serialization_roundtrip(self) -> None:
        rows = _sample_rows()
        slots, _ = self.intake.ingest_rows(rows)
        profile = self.standard.fit_profile(slots, "v-ser")
        vecs = self.standard.transform_slots(slots, profile)
        verdicts, _ = self.guard.evaluate_shard("SER", vecs)
        pack = self.reducer.reduce_vectors(vecs, verdicts, "SER", "v-ser")
        restored = ShardMomentPack.from_dict(pack.to_dict())
        self.assertEqual(
            self.reducer.finalize_summary(pack),
            self.reducer.finalize_summary(restored),
        )

    def test_cross_recipe_merge_raises(self) -> None:
        p1 = self.reducer.empty_pack("A", "v1")
        p2 = self.reducer.empty_pack("B", "v2")
        with self.assertRaises(ValueError):
            self.reducer.merge_packs(p1, p2)


if __name__ == "__main__":
    unittest.main()
