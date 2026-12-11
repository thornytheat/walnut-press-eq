from __future__ import annotations

import unittest

from walnut_press_eq.cake_gradient import CakeGradientService
from walnut_press_eq.expeller_guard import ExpellerGuardService
from walnut_press_eq.kernel_intake import KernelIntakeService, PressTelemetryRow, PressWindowSpec
from walnut_press_eq.oil_standard import OilStandardService
from walnut_press_eq.pipeline import WalnutPressOrchestrator
from walnut_press_eq.residual_eval import ResidualEvalService


class TestResidualEval(unittest.TestCase):
    def setUp(self) -> None:
        self.intake = KernelIntakeService()
        self.standard = OilStandardService()
        self.guard = ExpellerGuardService()
        self.gradient = CakeGradientService()
        self.evaluator = ResidualEvalService(
            intake=self.intake,
            standard=self.standard,
            guard=self.guard,
            gradient=self.gradient,
        )
        self.demo_rows = [
            PressTelemetryRow.from_dict(item)
            for item in WalnutPressOrchestrator(":memory:").build_demo_records()
        ]

    def test_five_state_equivalence_strict_parity(self) -> None:
        report = self.evaluator.verify_five_state_equivalence(
            raw_rows=self.demo_rows,
            recipe_ver="eval-v1",
            micro_batch_size=4,
            shuffle_seed=2026,
            tolerance=1e-11,
        )
        self.assertTrue(report.passed)
        self.assertEqual(
            set(report.mode_names),
            {
                "single_record",
                "micro_batch",
                "full_batch",
                "shuffled_order",
                "multi_shard_merge",
            },
        )
        self.assertLessEqual(report.max_mean_diff, 1e-11)
        self.assertLessEqual(report.max_var_diff, 1e-11)
        self.assertLessEqual(report.max_weight_diff, 1e-11)
        self.assertLessEqual(report.max_bias_diff, 1e-11)

    def test_five_state_parity_with_window_and_fault_records(self) -> None:
        extended = list(self.demo_rows)
        extended.append(
            PressTelemetryRow(
                sample_uid="FAULT-OUT-WIN",
                expeller_id="EX-01",
                chamber_zone=1,
                press_epoch_ms=1711990000000,
                batch_seq=0,
                cultivar="standard_yangbi",
                cavity_mask=True,
                moisture_pct=5.2,
                barrel_temp_c=88.0,
                auger_rpm=22.0,
                cake_gap_mm=1.2,
                feed_kg_hr=340.0,
                oil_content_pct=63.0,
                residual_oil_pct=8.1,
            )
        )
        extended.append(
            PressTelemetryRow(
                sample_uid="FAULT-THERMO",
                expeller_id="EX-02",
                chamber_zone=2,
                press_epoch_ms=1712000019000,
                batch_seq=3,
                cultivar="standard_yangbi",
                cavity_mask=True,
                moisture_pct=5.2,
                barrel_temp_c=230.0,
                auger_rpm=22.0,
                cake_gap_mm=1.2,
                feed_kg_hr=340.0,
                oil_content_pct=63.0,
                residual_oil_pct=8.1,
            )
        )
        window = PressWindowSpec(start_ms=1712000000000, end_ms=1712000030000)
        report = self.evaluator.verify_five_state_equivalence(
            raw_rows=extended,
            recipe_ver="eval-win",
            window=window,
            micro_batch_size=3,
            tolerance=1e-11,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.modes["full_batch"].active_count, 11)

    def test_reconcile_residuals_improves_rmse_after_step(self) -> None:
        slots, _ = self.intake.ingest_rows(self.demo_rows)
        profile = self.standard.fit_profile(slots, "eval-rec")
        vecs = self.standard.transform_slots(slots, profile)
        verdicts, _ = self.guard.evaluate_shard("ALL", vecs)

        pre_model = self.gradient.init_model("eval-rec", learning_rate=0.08)
        acc = self.gradient.create_accumulator("eval-rec")
        acc = self.gradient.accumulate_micro_batch(pre_model, acc, vecs, verdicts)
        post_model, _, _ = self.gradient.apply_accumulated_step(pre_model, acc)

        audit = self.evaluator.reconcile_residuals(pre_model, post_model, vecs, verdicts)
        self.assertEqual(audit.valid_count, 11)
        self.assertEqual(audit.masked_count, 1)
        self.assertTrue(audit.rmse_improved)
        self.assertLess(audit.post_rmse, audit.pre_rmse)

    def test_reconcile_handles_empty_valid_set_cleanly(self) -> None:
        only_masked = [r for r in self.demo_rows if not r.cavity_mask]
        slots, _ = self.intake.ingest_rows(only_masked)
        profile = self.standard.fit_profile(slots, "eval-empty")
        vecs = self.standard.transform_slots(slots, profile)
        verdicts, _ = self.guard.evaluate_shard("EMPTY", vecs)
        model = self.gradient.init_model("eval-empty")
        audit = self.evaluator.reconcile_residuals(model, model, vecs, verdicts)
        self.assertEqual(audit.valid_count, 0)
        self.assertEqual(audit.masked_count, 1)
        self.assertEqual(audit.post_rmse, 0.0)

    def test_benchmark_reports_throughput_p95_and_peak_kb(self) -> None:
        metrics = self.evaluator.run_benchmark(runs=30, pack_size=16)
        self.assertEqual(metrics.runs, 30)
        self.assertEqual(metrics.total_records, 480)
        self.assertGreater(metrics.throughput_records_per_sec, 100.0)
        self.assertGreaterEqual(metrics.p95_ms, metrics.p50_ms)
        self.assertGreater(metrics.peak_kb, 0.0)
        self.assertGreater(metrics.linear_scaling_ratio, 0.0)

    def test_benchmark_invalid_arguments_raise(self) -> None:
        with self.assertRaises(ValueError):
            self.evaluator.run_benchmark(runs=0, pack_size=16)
        with self.assertRaises(ValueError):
            self.evaluator.run_benchmark(runs=10, pack_size=0)


if __name__ == "__main__":
    unittest.main()
