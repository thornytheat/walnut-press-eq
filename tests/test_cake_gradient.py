from __future__ import annotations

import unittest

from walnut_press_eq.cake_gradient import BAND_NAMES, CakeGradientService, PressRidgeModel
from walnut_press_eq.expeller_guard import ExpellerGuardService
from walnut_press_eq.kernel_intake import KernelIntakeService, PressTelemetryRow
from walnut_press_eq.oil_standard import OilStandardService


def _training_rows() -> list[PressTelemetryRow]:
    base_ms = 1713000000000
    specs = [
        ("G-01", "EX-01", 1, "standard_yangbi", True, 4.7, 87.0, 23.0, 1.15, 330.0, 63.0, 7.90),
        ("G-02", "EX-01", 2, "standard_yangbi", True, 5.8, 92.0, 25.0, 1.32, 355.0, 63.8, 8.70),
        ("G-03", "EX-02", 1, "yunnan_thin", True, 4.3, 85.0, 21.5, 1.50, 395.0, 71.0, 14.90),
        ("G-04", "EX-02", 2, "aksu_paper", True, 4.6, 89.0, 22.5, 1.44, 380.0, 69.5, 13.80),
        ("G-05", "EX-03", 1, "mountain_roast", True, 6.5, 97.0, 27.0, 1.08, 405.0, 60.8, 7.35),
        ("G-06", "EX-03", 2, "standard_yangbi", True, 4.9, 90.0, 24.0, 1.24, 360.0, 63.6, 8.15),
        ("G-07", "EX-01", 3, "standard_yangbi", False, 5.0, 82.0, 20.0, 1.20, 0.0, 63.0, 2.00),
        ("G-08", "EX-02", 3, "standard_yangbi", True, 5.5, 240.0, 24.0, 1.25, 350.0, 63.2, 8.50),
    ]
    return [
        PressTelemetryRow(
            sample_uid=s[0],
            expeller_id=s[1],
            chamber_zone=s[2],
            press_epoch_ms=base_ms + i * 1000,
            batch_seq=i,
            cultivar=s[3],
            cavity_mask=s[4],
            moisture_pct=s[5],
            barrel_temp_c=s[6],
            auger_rpm=s[7],
            cake_gap_mm=s[8],
            feed_kg_hr=s[9],
            oil_content_pct=s[10],
            residual_oil_pct=s[11],
        )
        for i, s in enumerate(specs)
    ]


class TestCakeGradient(unittest.TestCase):
    def setUp(self) -> None:
        self.intake = KernelIntakeService()
        self.standard = OilStandardService()
        self.guard = ExpellerGuardService()
        self.gradient = CakeGradientService()

    def _prepare(self, recipe_ver: str = "press-v1"):
        rows = _training_rows()
        slots, _ = self.intake.ingest_rows(rows)
        profile = self.standard.fit_profile(slots, recipe_ver=recipe_ver)
        vecs = self.standard.transform_slots(slots, profile)
        verdicts, _ = self.guard.evaluate_shard("ALL", vecs)
        return vecs, verdicts

    def test_micro_batch_accumulation_equals_full_batch_step(self) -> None:
        vecs, verdicts = self._prepare("press-eq")
        model = self.gradient.init_model("press-eq")

        full_acc = self.gradient.create_accumulator("press-eq")
        full_acc = self.gradient.accumulate_micro_batch(model, full_acc, vecs, verdicts)
        full_model, full_out, _ = self.gradient.apply_accumulated_step(model, full_acc)

        unit_acc = self.gradient.create_accumulator("press-eq")
        for v, g in zip(vecs, verdicts):
            unit_acc = self.gradient.accumulate_micro_batch(model, unit_acc, [v], [g])
        unit_model, unit_out, _ = self.gradient.apply_accumulated_step(model, unit_acc)

        self.assertEqual(full_out.band_sample_counts, unit_out.band_sample_counts)
        for band in BAND_NAMES:
            self.assertAlmostEqual(
                full_model.band_biases[band], unit_model.band_biases[band], places=12
            )
            for wa, wb in zip(full_model.band_weights[band], unit_model.band_weights[band]):
                self.assertAlmostEqual(wa, wb, places=12)

    def test_merged_shard_accumulators_equal_single_batch(self) -> None:
        vecs, verdicts = self._prepare("press-sh")
        model = self.gradient.init_model("press-sh")

        acc_a = self.gradient.create_accumulator("press-sh")
        acc_b = self.gradient.create_accumulator("press-sh")
        acc_a = self.gradient.accumulate_micro_batch(model, acc_a, vecs[:4], verdicts[:4])
        acc_b = self.gradient.accumulate_micro_batch(model, acc_b, vecs[4:], verdicts[4:])
        merged = self.gradient.merge_accumulators(acc_b, acc_a)
        m_merged, _, _ = self.gradient.apply_accumulated_step(model, merged)

        acc_full = self.gradient.create_accumulator("press-sh")
        acc_full = self.gradient.accumulate_micro_batch(model, acc_full, vecs, verdicts)
        m_full, _, _ = self.gradient.apply_accumulated_step(model, acc_full)

        for band in BAND_NAMES:
            self.assertAlmostEqual(
                m_merged.band_biases[band], m_full.band_biases[band], places=12
            )
            for wa, wb in zip(m_merged.band_weights[band], m_full.band_weights[band]):
                self.assertAlmostEqual(wa, wb, places=12)

    def test_recipe_version_switch_clears_stale_gradients(self) -> None:
        vecs, verdicts = self._prepare("press-v1")
        model = self.gradient.init_model("press-v1")
        acc = self.gradient.create_accumulator("press-v1")
        acc = self.gradient.accumulate_micro_batch(model, acc, vecs, verdicts)
        self.assertGreater(acc.total_samples(), 0)

        new_model, cleared_acc = self.gradient.switch_recipe_version(
            model, acc, new_recipe_ver="press-v2", ridge_lambda=0.12
        )
        self.assertEqual(new_model.recipe_ver, "press-v2")
        self.assertEqual(new_model.version_reset_count, 1)
        self.assertEqual(new_model.step_count, 0)
        self.assertEqual(cleared_acc.recipe_ver, "press-v2")
        self.assertEqual(cleared_acc.total_samples(), 0)
        self.assertEqual(cleared_acc.total_weight(), 0.0)

    def test_recipe_version_mismatch_rejected_during_accumulate(self) -> None:
        vecs, verdicts = self._prepare("press-v1")
        model_v2 = self.gradient.init_model("press-v2")
        acc_v1 = self.gradient.create_accumulator("press-v1")
        with self.assertRaises(ValueError):
            self.gradient.accumulate_micro_batch(model_v2, acc_v1, vecs, verdicts)
        acc_v2 = self.gradient.create_accumulator("press-v2")
        with self.assertRaises(ValueError):
            self.gradient.accumulate_micro_batch(model_v2, acc_v2, vecs, verdicts)

    def test_gradient_norm_clipping_enforced(self) -> None:
        vecs, verdicts = self._prepare("press-clip")
        model = self.gradient.init_model(
            "press-clip", learning_rate=0.1, max_grad_norm=0.25, robust_delta=5.0
        )
        acc = self.gradient.create_accumulator("press-clip")
        acc = self.gradient.accumulate_micro_batch(model, acc, vecs, verdicts)
        next_model, outcome, _ = self.gradient.apply_accumulated_step(model, acc)
        self.assertTrue(len(outcome.clipped_bands) >= 1)
        for band in outcome.clipped_bands:
            delta_b = abs(next_model.band_biases[band] - model.band_biases[band])
            self.assertLessEqual(delta_b, 0.1 * 0.25 + 1e-12)

    def test_masked_and_isolated_records_skipped_in_accumulator(self) -> None:
        vecs, verdicts = self._prepare("press-skip")
        model = self.gradient.init_model("press-skip")
        acc = self.gradient.create_accumulator("press-skip")
        acc = self.gradient.accumulate_micro_batch(model, acc, vecs, verdicts)
        self.assertEqual(acc.skipped_masked, 1)
        self.assertEqual(acc.skipped_isolated, 1)
        self.assertEqual(acc.total_samples(), 6)

    def test_model_serialization_roundtrip_and_band_routing(self) -> None:
        vecs, verdicts = self._prepare("press-ser")
        model = self.gradient.init_model("press-ser")
        acc = self.gradient.create_accumulator("press-ser")
        acc = self.gradient.accumulate_micro_batch(model, acc, vecs, verdicts)
        stepped, _, _ = self.gradient.apply_accumulated_step(model, acc)
        restored = PressRidgeModel.from_dict(stepped.to_dict())
        self.assertEqual(stepped, restored)
        bands = {self.gradient.route_band(v) for v in vecs if v.active_press}
        self.assertEqual(bands, set(BAND_NAMES))


if __name__ == "__main__":
    unittest.main()
