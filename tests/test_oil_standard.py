from __future__ import annotations

import math
import unittest

from walnut_press_eq.kernel_intake import KernelIntakeService, PressTelemetryRow
from walnut_press_eq.oil_standard import NutScalerProfile, OilStandardService


def _make_row(
    uid: str,
    moisture: float = 5.5,
    temp: float = 90.0,
    rpm: float = 24.0,
    gap: float = 1.2,
    feed: float = 350.0,
    oil: float = 63.5,
    cavity: bool = True,
) -> PressTelemetryRow:
    return PressTelemetryRow(
        sample_uid=uid,
        expeller_id="EX-01",
        chamber_zone=1,
        press_epoch_ms=1710000000000,
        batch_seq=0,
        cultivar="standard_yangbi",
        cavity_mask=cavity,
        moisture_pct=moisture,
        barrel_temp_c=temp,
        auger_rpm=rpm,
        cake_gap_mm=gap,
        feed_kg_hr=feed,
        oil_content_pct=oil,
        residual_oil_pct=8.2,
    )


class TestOilStandard(unittest.TestCase):
    def setUp(self) -> None:
        self.intake = KernelIntakeService()
        self.standard = OilStandardService()

    def test_extreme_large_scale_1e120_no_overflow(self) -> None:
        rows = [
            _make_row("BIG-1", feed=1.0e120),
            _make_row("BIG-2", feed=2.0e120),
            _make_row("BIG-3", feed=3.0e120),
        ]
        slots, _ = self.intake.ingest_rows(rows)
        profile = self.standard.fit_profile(slots, recipe_ver="r-big")
        feed_axis = profile.axes[4]
        self.assertFalse(feed_axis.zero_variance)
        self.assertTrue(math.isfinite(feed_axis.center))
        self.assertTrue(math.isfinite(feed_axis.scale))
        self.assertGreater(feed_axis.scale_exponent, 390)

        vecs = self.standard.transform_slots(slots, profile)
        zs = [v.scaled_features[4] for v in vecs]
        expected_edge = math.sqrt(1.5)
        self.assertAlmostEqual(zs[0], -expected_edge, places=11)
        self.assertAlmostEqual(zs[1], 0.0, places=11)
        self.assertAlmostEqual(zs[2], expected_edge, places=11)

    def test_extreme_tiny_scale_1e_minus_120_no_underflow(self) -> None:
        rows = [
            _make_row("TINY-1", gap=1.0e-120),
            _make_row("TINY-2", gap=2.0e-120),
            _make_row("TINY-3", gap=3.0e-120),
        ]
        slots, _ = self.intake.ingest_rows(rows)
        profile = self.standard.fit_profile(slots, recipe_ver="r-tiny")
        gap_axis = profile.axes[3]
        self.assertFalse(gap_axis.zero_variance)
        self.assertGreater(gap_axis.scale, 0.0)
        self.assertLess(gap_axis.scale_exponent, -390)

        vecs = self.standard.transform_slots(slots, profile)
        zs = [v.scaled_features[3] for v in vecs]
        expected_edge = math.sqrt(1.5)
        self.assertAlmostEqual(zs[0], -expected_edge, places=11)
        self.assertAlmostEqual(zs[1], 0.0, places=11)
        self.assertAlmostEqual(zs[2], expected_edge, places=11)

    def test_sentinel_codes_and_nan_isolated_from_stats(self) -> None:
        rows = [
            _make_row("OK-1", moisture=4.0, temp=80.0),
            _make_row("OK-2", moisture=6.0, temp=100.0),
            _make_row("SENT-1", moisture=-999.0, temp=-888.0),
            _make_row("SENT-2", moisture=math.nan, temp=math.inf),
        ]
        slots, _ = self.intake.ingest_rows(rows)
        profile = self.standard.fit_profile(slots, recipe_ver="r-sent")
        self.assertAlmostEqual(profile.axes[0].center, 5.0, places=12)
        self.assertAlmostEqual(profile.axes[0].scale, 1.0, places=12)
        self.assertEqual(profile.axes[0].sentinel_count, 2)
        self.assertAlmostEqual(profile.axes[1].center, 90.0, places=12)

        vecs = self.standard.transform_slots(slots, profile)
        by_uid = {v.sample_uid: v for v in vecs}
        self.assertEqual(by_uid["SENT-1"].scaled_features[0], 0.0)
        self.assertFalse(by_uid["SENT-1"].valid_mask[0])
        self.assertEqual(by_uid["SENT-1"].sentinel_hits, 2)
        self.assertEqual(by_uid["SENT-2"].sentinel_hits, 2)

    def test_zero_variance_column_protected_no_nan(self) -> None:
        rows = [
            _make_row("ZV-1", rpm=24.0, moisture=4.5),
            _make_row("ZV-2", rpm=24.0, moisture=5.5),
            _make_row("ZV-3", rpm=24.0, moisture=6.5),
        ]
        slots, _ = self.intake.ingest_rows(rows)
        profile = self.standard.fit_profile(slots, recipe_ver="r-zv")
        self.assertTrue(profile.axes[2].zero_variance)
        vecs = self.standard.transform_slots(slots, profile)
        for vec in vecs:
            self.assertEqual(vec.scaled_features[2], 0.0)
            self.assertIn("auger_rpm", vec.zero_var_dims)
            self.assertTrue(all(math.isfinite(x) for x in vec.scaled_features))

    def test_masked_cavity_rows_excluded_from_fit_profile(self) -> None:
        rows = [
            _make_row("A-1", temp=80.0, cavity=True),
            _make_row("A-2", temp=100.0, cavity=True),
            _make_row("CAV-1", temp=5000.0, cavity=False),
        ]
        slots, _ = self.intake.ingest_rows(rows)
        profile = self.standard.fit_profile(slots, recipe_ver="r-mask")
        self.assertAlmostEqual(profile.axes[1].center, 90.0, places=12)
        self.assertEqual(profile.axes[1].valid_count, 2)

    def test_profile_serialization_roundtrip_and_audit(self) -> None:
        rows = [
            _make_row("P-1", moisture=4.5, feed=1.0e50),
            _make_row("P-2", moisture=6.5, feed=3.0e50),
            _make_row("P-3", moisture=-999.0, feed=2.0e50),
        ]
        slots, _ = self.intake.ingest_rows(rows)
        profile = self.standard.fit_profile(slots, recipe_ver="r-rt")
        restored = NutScalerProfile.from_dict(profile.to_dict())
        self.assertEqual(restored.recipe_ver, "r-rt")
        self.assertEqual(len(restored.axes), 6)
        vecs = self.standard.transform_slots(slots, restored)
        audit = self.standard.audit_scaling(vecs, restored)
        self.assertEqual(audit.sentinel_isolated_total, 1)
        self.assertIn("feed_kg_hr", audit.extreme_exponent_columns)

    def test_all_sentinel_column_returns_safe_zero_axis(self) -> None:
        axis = self.standard.compute_axis_statistics("moisture_pct", [-999.0, math.nan, -888.0])
        self.assertEqual(axis.valid_count, 0)
        self.assertEqual(axis.sentinel_count, 3)
        self.assertTrue(axis.zero_variance)
        self.assertEqual(axis.center, 0.0)


if __name__ == "__main__":
    unittest.main()
