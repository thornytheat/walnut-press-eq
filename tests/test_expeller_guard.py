from __future__ import annotations

import unittest

from walnut_press_eq.expeller_guard import ExpellerGuardService
from walnut_press_eq.kernel_intake import KernelIntakeService, PressTelemetryRow
from walnut_press_eq.oil_standard import OilStandardService


def _build_vec(
    uid: str,
    cultivar: str = "standard_yangbi",
    moisture: float = 5.4,
    temp: float = 90.0,
    rpm: float = 24.0,
    gap: float = 1.25,
    feed: float = 350.0,
    oil: float = 63.5,
    residual: float = 8.4,
    cavity: bool = True,
):
    intake = KernelIntakeService()
    standard = OilStandardService()
    base = [
        PressTelemetryRow("BASE-1", "EX-01", 1, 1000, 0, "standard_yangbi", True, 5.0, 85.0, 22.0, 1.1, 320.0, 62.5, 8.0),
        PressTelemetryRow("BASE-2", "EX-01", 1, 1010, 0, "standard_yangbi", True, 6.0, 95.0, 26.0, 1.4, 380.0, 64.5, 8.8),
        PressTelemetryRow(uid, "EX-01", 2, 1020, 1, cultivar, cavity, moisture, temp, rpm, gap, feed, oil, residual),
    ]
    slots, _ = intake.ingest_rows(base)
    profile = standard.fit_profile(slots[:2], recipe_ver="guard-v1")
    vecs = standard.transform_slots(slots, profile)
    return [v for v in vecs if v.sample_uid == uid][0]


class TestExpellerGuard(unittest.TestCase):
    def setUp(self) -> None:
        self.guard = ExpellerGuardService()

    def test_thermocouple_fly_point_isolated_with_zero_weight(self) -> None:
        vec = _build_vec("FLY-TEMP", temp=248.5)
        verdict = self.guard.evaluate_vector(vec)
        self.assertEqual(verdict.status, "isolated")
        self.assertEqual(verdict.weight, 0.0)
        self.assertTrue(any(f.code == "thermocouple_fly_point" for f in verdict.flags))

    def test_auger_chamber_jam_isolated(self) -> None:
        vec = _build_vec("JAM-01", rpm=0.3, feed=360.0)
        verdict = self.guard.evaluate_vector(vec)
        self.assertEqual(verdict.status, "isolated")
        self.assertEqual(verdict.weight, 0.0)
        self.assertTrue(any(f.code == "auger_chamber_jam" for f in verdict.flags))

    def test_residual_oil_physical_bound_breach_isolated(self) -> None:
        vec_high = _build_vec("OIL-HIGH", residual=34.0)
        vec_low = _build_vec("OIL-LOW", residual=0.4)
        self.assertEqual(self.guard.evaluate_vector(vec_high).status, "isolated")
        self.assertEqual(self.guard.evaluate_vector(vec_low).status, "isolated")

    def test_high_oil_thin_shell_long_tail_preserved_full_weight(self) -> None:
        yunnan = _build_vec("YN-THIN", cultivar="yunnan_thin", oil=71.2, residual=15.6)
        aksu = _build_vec("AKSU-PAPER", cultivar="aksu_paper", oil=69.5, residual=15.1)
        std_high = _build_vec("STD-DRIFT", cultivar="standard_yangbi", oil=63.2, residual=15.1)

        v_yn = self.guard.evaluate_vector(yunnan)
        v_ak = self.guard.evaluate_vector(aksu)
        v_std = self.guard.evaluate_vector(std_high)

        self.assertEqual(v_yn.status, "accepted")
        self.assertEqual(v_yn.weight, 1.0)
        self.assertTrue(v_yn.long_tail_preserved)

        self.assertEqual(v_ak.status, "accepted")
        self.assertEqual(v_ak.weight, 1.0)
        self.assertTrue(v_ak.long_tail_preserved)

        self.assertEqual(v_std.status, "downweighted")
        self.assertLess(v_std.weight, 1.0)
        self.assertFalse(v_std.long_tail_preserved)

    def test_soft_thermal_drift_and_sentinel_degradation_downweighted(self) -> None:
        vec = _build_vec("DRIFT-1", temp=156.0, moisture=-999.0, feed=-888.0)
        verdict = self.guard.evaluate_vector(vec)
        self.assertEqual(verdict.status, "downweighted")
        self.assertGreater(verdict.weight, 0.0)
        self.assertLess(verdict.weight, 0.5)

    def test_shard_quarantine_recommended_when_half_faulty(self) -> None:
        vecs = [
            _build_vec("S-OK", temp=90.0),
            _build_vec("S-MASK", cavity=False),
            _build_vec("S-BAD-1", temp=230.0),
            _build_vec("S-BAD-2", rpm=0.2, feed=340.0),
        ]
        verdicts, decision = self.guard.evaluate_shard("SHARD-EX02", vecs)
        self.assertEqual(len(verdicts), 4)
        self.assertEqual(decision.accepted_count, 1)
        self.assertEqual(decision.masked_count, 1)
        self.assertEqual(decision.isolated_count, 2)
        self.assertTrue(decision.quarantine_recommended)


if __name__ == "__main__":
    unittest.main()
