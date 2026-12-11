from __future__ import annotations

import json
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from walnut_press_eq.cake_gradient import PressRidgeModel
from walnut_press_eq.http_api import create_server
from walnut_press_eq.pipeline import WalnutPressOrchestrator
from walnut_press_eq.press_archive import ArchiveConflictError

KEYS = (
    "sample_uid", "expeller_id", "chamber_zone", "batch_seq", "cultivar", "cavity_mask",
    "moisture_pct", "barrel_temp_c", "auger_rpm", "cake_gap_mm", "feed_kg_hr",
    "oil_content_pct", "residual_oil_pct",
)
BASE_MS = 1713000000000


def make_row(
    uid: str,
    expeller: str,
    seq: int,
    *,
    cultivar: str = "standard_yangbi",
    cavity: bool = True,
    moisture: float = 5.4,
    temp: float = 90.0,
    rpm: float = 24.0,
    gap: float = 1.25,
    feed: float = 350.0,
    oil: float = 63.5,
    residual: float = 8.3,
) -> dict:
    data = dict(zip(
        KEYS,
        (uid, expeller, (seq % 4) + 1, seq, cultivar, cavity, moisture, temp, rpm, gap, feed, oil, residual),
    ))
    data["press_epoch_ms"] = BASE_MS + seq * 1000
    return data


CLEAN_SPECS: dict[str, list[tuple]] = {
    "EX-02": [
        ("aksu_paper", 4.7, 90.0, 23.0, 1.45, 375.0, 69.8, 13.95),
        ("mountain_roast", 6.4, 96.0, 27.0, 1.15, 330.0, 60.5, 7.65),
        ("aksu_paper", 4.6, 89.0, 22.5, 1.40, 385.0, 69.4, 13.70),
        ("standard_yangbi", 5.6, 93.0, 25.0, 1.28, 360.0, 63.6, 8.55),
        ("mountain_roast", 6.8, 98.0, 28.0, 1.12, 325.0, 60.2, 7.40),
        ("aksu_paper", 4.9, 91.5, 23.6, 1.42, 380.0, 69.6, 14.10),
    ],
    "EX-03": [
        ("standard_yangbi", 4.9, 94.0, 26.0, 1.10, 410.0, 64.1, 7.80),
        ("yunnan_thin", 4.2, 84.5, 21.5, 1.55, 425.0, 70.6, 15.10),
        ("mountain_roast", 6.9, 101.0, 28.0, 1.05, 400.0, 61.0, 7.25),
        ("standard_yangbi", 5.3, 93.0, 25.0, 1.22, 415.0, 63.9, 7.95),
        ("yunnan_thin", 4.5, 85.5, 22.2, 1.52, 420.0, 71.0, 14.80),
        ("mountain_roast", 6.6, 99.0, 27.5, 1.08, 405.0, 60.8, 7.50),
    ],
}


def build_clean_records() -> list[dict]:
    records: list[dict] = []
    seq = 0
    for expeller, specs in CLEAN_SPECS.items():
        for j, (cult, moisture, temp, rpm, gap, feed, oil, residual) in enumerate(specs):
            records.append(
                make_row(
                    f"CLEAN-{expeller}-{j}", expeller, seq, cultivar=cult,
                    moisture=moisture, temp=temp, rpm=rpm, gap=gap, feed=feed,
                    oil=oil, residual=residual,
                )
            )
            seq += 1
    return records


def build_bad_first_batch() -> list[dict]:
    return [
        make_row("BAD-01", "EX-01", 100, moisture=5.2, temp=89.0, rpm=24.0, gap=1.25, feed=350.0, oil=63.4, residual=8.2),
        make_row("BAD-02", "EX-01", 101, moisture=5.7, temp=92.0, rpm=25.0, gap=1.32, feed=352.0, oil=63.7, residual=8.5),
        make_row("BAD-SPIKE-T", "EX-01", 102, moisture=-999.0, temp=265.0, rpm=0.4, gap=1.2, feed=380.0, oil=63.0, residual=41.5),
        make_row("BAD-SPIKE-JAM", "EX-01", 103, moisture=5.1, temp=90.0, rpm=0.3, gap=1.2, feed=360.0, oil=63.0, residual=8.1),
    ]


def _align(orch: WalnutPressOrchestrator, *, batch_id: str, shard_id: str, idem: str, rev: int,
           records: list[dict], micro: int = 3) -> dict:
    return orch.align_batch({
        "batch_id": batch_id,
        "shard_id": shard_id,
        "recipe_ver": orch.active_recipe_ver,
        "idempotency_key": idem,
        "expected_revision": rev,
        "micro_batch_size": micro,
        "records": records,
    })


class TestCalibrationGate(unittest.TestCase):
    def test_single_machine_spiky_first_batch_stays_provisional_and_spike_excluded(self) -> None:
        orch = WalnutPressOrchestrator(":memory:")
        try:
            result = _align(
                orch, batch_id="BP-FIRST", shard_id="SHARD-EX01-FIRST", idem="first-1", rev=0,
                records=build_bad_first_batch(), micro=2,
            )
            cal = result["calibration"]
            self.assertFalse(cal["ready"])
            self.assertEqual(cal["status"], "provisional")
            readiness = cal["readiness"]
            self.assertEqual(readiness["expeller_count"], 1)
            self.assertEqual(readiness["clean_sample_count"], 2)
            self.assertTrue(any("single_expeller" in reason for reason in readiness["reasons"]))
            # The two fly points are hard-isolated and must not move the baseline.
            temp_axis = cal["profile"]["axes"][1]
            self.assertAlmostEqual(temp_axis["center"], (89.0 + 92.0) / 2.0, places=10)
            # Morning prediction is still produced from the provisional calibration.
            self.assertEqual(result["receipt"]["revision_no"], 1)
            self.assertIn("band_weights", result["model"])
        finally:
            orch.close()

    def test_constant_cake_gap_cannot_enable_line_calibration(self) -> None:
        orch = WalnutPressOrchestrator(":memory:")
        try:
            records = [
                make_row("GAP-1", "EX-01", 200, moisture=5.1, temp=88.0, rpm=24.0, gap=1.20, feed=340.0),
                make_row("GAP-2", "EX-01", 201, moisture=5.8, temp=92.0, rpm=25.0, gap=1.20, feed=355.0),
                make_row("GAP-3", "EX-02", 202, moisture=4.7, temp=90.0, rpm=23.0, gap=1.20, feed=375.0),
                make_row("GAP-4", "EX-02", 203, moisture=6.4, temp=96.0, rpm=27.0, gap=1.20, feed=330.0),
            ]
            result = _align(
                orch, batch_id="BP-GAP", shard_id="SHARD-CONST-GAP", idem="gap-1", rev=0,
                records=records, micro=2,
            )
            cal = result["calibration"]
            self.assertFalse(cal["ready"])
            self.assertIn("cake_gap_mm", cal["readiness"]["constant_columns"])
            self.assertTrue(any("constant_feature_column:cake_gap_mm" in r for r in cal["readiness"]["reasons"]))
        finally:
            orch.close()

    def test_gate_enables_once_multiple_machines_have_clean_varied_evidence(self) -> None:
        orch = WalnutPressOrchestrator(":memory:")
        try:
            ex02 = [r for r in build_clean_records() if r["expeller_id"] == "EX-02"]
            ex03 = [r for r in build_clean_records() if r["expeller_id"] == "EX-03"]
            r1 = _align(orch, batch_id="BP-E2", shard_id="SHARD-EX02", idem="e2", rev=0, records=ex02)
            self.assertFalse(r1["calibration"]["ready"])
            r2 = _align(
                orch, batch_id="BP-E3", shard_id="SHARD-EX03", idem="e3",
                rev=r1["receipt"]["revision_no"], records=list(reversed(ex03)),
            )
            cal = r2["calibration"]
            self.assertTrue(cal["ready"])
            self.assertEqual(cal["status"], "line_ready")
            self.assertEqual(cal["readiness"]["expeller_count"], 2)
            self.assertEqual(cal["readiness"]["clean_sample_count"], 12)
            self.assertEqual(cal["readiness"]["constant_columns"], [])
            self.assertTrue(orch.calibration_state()["ready"])
        finally:
            orch.close()


class TestRetractRealignment(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp.name) / "press-governance.sqlite3"
        self.clean = build_clean_records()
        self.bad = build_bad_first_batch()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _reference_clean_whole_batch(self) -> dict:
        ref = WalnutPressOrchestrator(":memory:")
        try:
            result = _align(
                ref, batch_id="BP-CLEAN-REF", shard_id="SHARD-CLEAN-REF", idem="clean-ref",
                rev=0, records=self.clean, micro=10000,
            )
            return result
        finally:
            ref.close()

    def _run_with_clean_partition(self, group_size: int, shuffle_groups: bool) -> dict:
        orch = WalnutPressOrchestrator(db_path=self.db_path)
        try:
            first = _align(
                orch, batch_id="BP-FIRST-BAD", shard_id="SHARD-FIRST-BAD", idem="first-bad",
                rev=0, records=self.bad, micro=2,
            )
            self.assertFalse(first["calibration"]["ready"])
            rev = first["receipt"]["revision_no"]

            groups = [self.clean[i:i + group_size] for i in range(0, len(self.clean), group_size)]
            group_order = list(range(len(groups)))
            if shuffle_groups:
                group_order.reverse()
            for pos, gi in enumerate(group_order):
                group_records = list(reversed(groups[gi]))  # out-of-order input
                r = _align(
                    orch, batch_id=f"BP-CLEAN-{gi}", shard_id=f"SHARD-CLEAN-G{gi}",
                    idem=f"clean-g-{gi}", rev=rev, records=group_records, micro=2,
                )
                rev = r["receipt"]["revision_no"]

            retracted = orch.retract_shard("SHARD-FIRST-BAD", "thermocouple_fly_point", rev)
            self.assertEqual(retracted["retraction"]["remaining_shards"], len(groups))
            return retracted
        finally:
            orch.close()

    def test_retract_first_batch_aligns_to_clean_whole_batch_weights_and_calibration(self) -> None:
        ref_result = self._reference_clean_whole_batch()
        ref_model = PressRidgeModel.from_dict(ref_result["model"])
        ref_axes = ref_result["calibration"]["profile"]["axes"]

        for group_size in (12, 3, 2):
            with self.subTest(group_size=group_size):
                # Fresh database per partition shape.
                db = Path(self.tmp.name) / f"press-{group_size}.sqlite3"
                orch = WalnutPressOrchestrator(db_path=db)
                try:
                    first = _align(
                        orch, batch_id="BP-FIRST-BAD", shard_id="SHARD-FIRST-BAD", idem="first-bad",
                        rev=0, records=self.bad, micro=2,
                    )
                    rev = first["receipt"]["revision_no"]
                    groups = [self.clean[i:i + group_size] for i in range(0, len(self.clean), group_size)]
                    for gi, group in enumerate(reversed(groups)):
                        r = _align(
                            orch, batch_id=f"BP-CLEAN-{gi}", shard_id=f"SHARD-CLEAN-G{gi}",
                            idem=f"clean-g-{gi}-{group_size}", rev=rev,
                            records=list(reversed(group)), micro=2,
                        )
                        rev = r["receipt"]["revision_no"]
                    retracted = orch.retract_shard("SHARD-FIRST-BAD", "thermocouple_fly_point", rev)
                    rebuilt = PressRidgeModel.from_dict(retracted["latest_checkpoint"]["model_payload"])
                    cal = retracted["calibration"]

                    self.assertTrue(cal["ready"])
                    self.assertEqual(cal["readiness"]["clean_sample_count"], 12)
                    for band in ref_model.band_biases:
                        self.assertAlmostEqual(
                            rebuilt.band_biases[band], ref_model.band_biases[band], places=12,
                            msg=f"bias {band} group={group_size}",
                        )
                        for wa, wb in zip(rebuilt.band_weights[band], ref_model.band_weights[band]):
                            self.assertAlmostEqual(wa, wb, places=12, msg=f"weight {band} group={group_size}")
                    for axis_a, axis_b in zip(cal["profile"]["axes"], ref_axes):
                        self.assertAlmostEqual(axis_a["center"], axis_b["center"], places=12)
                        self.assertAlmostEqual(axis_a["scale"], axis_b["scale"], places=12)
                    self.assertEqual(rebuilt.step_count, 1)
                    self.assertEqual(orch.current_model.step_count, 1)
                finally:
                    orch.close()

    def test_partitioned_shuffled_arrival_matches_whole_clean_batch(self) -> None:
        ref_result = self._reference_clean_whole_batch()
        ref_model = PressRidgeModel.from_dict(ref_result["model"])
        retracted = self._run_with_clean_partition(group_size=3, shuffle_groups=True)
        rebuilt = PressRidgeModel.from_dict(retracted["latest_checkpoint"]["model_payload"])
        max_diff = max(
            abs(a - b)
            for band in ref_model.band_weights
            for a, b in zip(rebuilt.band_weights[band], ref_model.band_weights[band])
        )
        self.assertLessEqual(max_diff, 1e-11)
        self.assertEqual(
            sorted(retracted["calibration"]["source_shard_ids"]),
            [f"SHARD-CLEAN-G{i}" for i in range(4)],
        )


class TestIdempotentRetract(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp.name) / "press-retract.sqlite3"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _commit_scenario(self, orch: WalnutPressOrchestrator) -> int:
        first = _align(
            orch, batch_id="BP-BAD", shard_id="SHARD-BAD", idem="bad-1", rev=0,
            records=build_bad_first_batch(), micro=2,
        )
        rev = first["receipt"]["revision_no"]
        clean = build_clean_records()
        r2 = _align(
            orch, batch_id="BP-CLEAN", shard_id="SHARD-CLEAN", idem="clean-1",
            rev=rev, records=clean[:6], micro=3,
        )
        return r2["receipt"]["revision_no"]

    def test_restart_and_concurrent_retry_returns_original_receipt_once(self) -> None:
        orch = WalnutPressOrchestrator(db_path=self.db_path)
        try:
            latest = self._commit_scenario(orch)
            original = orch.retract_shard("SHARD-BAD", "fault_reason", latest)
            original_rev = original["retraction"]["new_revision"]
            original_ckpt = original["retraction"]["checkpoint_id"]
            self.assertFalse(original["retraction"]["replayed"])
        finally:
            orch.close()

        # Simulate process restart: fresh orchestrator over the same WAL database.
        reopened = WalnutPressOrchestrator(db_path=self.db_path)
        try:
            with ThreadPoolExecutor(max_workers=16) as pool:
                outcomes = list(pool.map(
                    lambda _: reopened.retract_shard("SHARD-BAD", "fault_reason"),
                    range(16),
                ))
            for outcome in outcomes:
                self.assertEqual(outcome["retraction"]["new_revision"], original_rev)
                self.assertEqual(outcome["retraction"]["checkpoint_id"], original_ckpt)
                self.assertTrue(outcome["retraction"]["replayed"])
                self.assertEqual(outcome["retraction"]["remaining_shards"], 1)

            snap = reopened.archive_state()
            self.assertEqual(snap["latest_revision"], original_rev)
            self.assertEqual([s["shard_id"] for s in snap["retracted_shards"]], ["SHARD-BAD"])
            receipt_count = reopened.archive._conn.execute(
                "SELECT COUNT(*) AS c FROM retraction_receipts WHERE shard_id = ?", ("SHARD-BAD",)
            ).fetchone()["c"]
            rollback_count = reopened.archive._conn.execute(
                "SELECT COUNT(*) AS c FROM batch_checkpoints WHERE status = 'ROLLED_BACK'"
            ).fetchone()["c"]
            self.assertEqual(receipt_count, 1)
            self.assertEqual(rollback_count, 1)
        finally:
            reopened.close()

    def test_concurrent_first_retract_across_instances_single_effect(self) -> None:
        setup = WalnutPressOrchestrator(db_path=self.db_path)
        try:
            latest = self._commit_scenario(setup)
        finally:
            setup.close()

        instances = [WalnutPressOrchestrator(db_path=self.db_path) for _ in range(6)]
        try:
            barrier = threading.Barrier(len(instances))

            def retract_one(orch: WalnutPressOrchestrator) -> dict:
                barrier.wait()
                return orch.retract_shard("SHARD-BAD", "concurrent_fault")

            with ThreadPoolExecutor(max_workers=len(instances)) as pool:
                outcomes = list(pool.map(retract_one, instances))

            identities = {
                (o["retraction"]["checkpoint_id"], o["retraction"]["new_revision"]) for o in outcomes
            }
            self.assertEqual(len(identities), 1)
            replayed = [o["retraction"].get("replayed", False) for o in outcomes]
            self.assertEqual(sum(1 for flag in replayed if not flag), 1)
            expected_rev = latest + 1
            self.assertTrue(all(o["retraction"]["new_revision"] == expected_rev for o in outcomes))

            archive = instances[0].archive
            self.assertEqual(
                archive._conn.execute(
                    "SELECT COUNT(*) AS c FROM retraction_receipts WHERE shard_id='SHARD-BAD'"
                ).fetchone()["c"],
                1,
            )
            self.assertEqual(
                archive._conn.execute(
                    "SELECT COUNT(*) AS c FROM batch_checkpoints WHERE status='ROLLED_BACK'"
                ).fetchone()["c"],
                1,
            )
        finally:
            for orch in instances:
                orch.close()

    def test_different_reason_duplicate_still_conflicts_but_explicit_replay_returns_receipt(self) -> None:
        orch = WalnutPressOrchestrator(db_path=self.db_path)
        try:
            latest = self._commit_scenario(orch)
            first = orch.retract_shard("SHARD-BAD", "fault_reason", latest)
            with self.assertRaises(ArchiveConflictError) as ctx:
                orch.retract_shard("SHARD-BAD", "a_different_new_instruction")
            self.assertEqual(ctx.exception.code, "shard_already_retracted")

            replay = orch.retract_shard("SHARD-BAD", "a_different_new_instruction", replay=True)
            self.assertTrue(replay["retraction"]["replayed"])
            self.assertEqual(replay["retraction"]["checkpoint_id"], first["retraction"]["checkpoint_id"])

            with self.assertRaises(KeyError):
                orch.retract_shard("SHARD-MISSING", "missing")
        finally:
            orch.close()


class TestHttpCalibrationAndRetract(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp.name) / "press-http.sqlite3"
        self.server = create_server(host="127.0.0.1", port=0, db_path=str(self.db_path), quiet=True)
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.server.orchestrator.close()
        self.thread.join(timeout=2)
        self.tmp.cleanup()

    def _req(self, method: str, path: str, body: dict | None = None):
        data = None if body is None else json.dumps(body).encode("utf-8")
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req = Request(f"{self.base}{path}", data=data, headers=headers, method=method)
        try:
            with urlopen(req, timeout=10) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except HTTPError as err:
            return err.code, json.loads(err.read().decode("utf-8"))

    def test_calibration_endpoint_and_concurrent_http_retract(self) -> None:
        bad = build_bad_first_batch()
        clean = build_clean_records()
        s1, r1 = self._req("POST", "/oilpress/batches/align", {
            "batch_id": "HTTP-BAD", "shard_id": "HTTP-BAD-SHARD", "idempotency_key": "http-bad",
            "expected_revision": 0, "micro_batch_size": 2, "records": bad,
        })
        self.assertEqual(s1, 200)
        self.assertFalse(r1["calibration"]["ready"])

        s2, r2 = self._req("POST", "/oilpress/batches/align", {
            "batch_id": "HTTP-CLEAN", "shard_id": "HTTP-CLEAN-SHARD", "idempotency_key": "http-clean",
            "expected_revision": r1["receipt"]["revision_no"], "micro_batch_size": 4, "records": clean,
        })
        self.assertEqual(s2, 200)
        self.assertTrue(r2["calibration"]["ready"])

        sc, cal = self._req("GET", "/oilpress/calibration")
        self.assertEqual(sc, 200)
        self.assertTrue(cal["ready"])

        body = {"shard_id": "HTTP-BAD-SHARD", "reason": "thermocouple_drift", "expected_revision": 2}
        with ThreadPoolExecutor(max_workers=10) as pool:
            responses = list(pool.map(lambda _: self._req("POST", "/oilpress/shards/retract", body), range(10)))
        self.assertTrue(all(status == 200 for status, _ in responses))
        identities = {
            (r["retraction"]["checkpoint_id"], r["retraction"]["new_revision"]) for _, r in responses
        }
        self.assertEqual(len(identities), 1)
        all_receipts = [r["retraction"] for _, r in responses]
        self.assertEqual(sum(1 for r in all_receipts if not r.get("replayed", False)), 1)
        self.assertTrue(all(r["new_revision"] == 3 for r in all_receipts))
        self.assertEqual(responses[0][1]["retraction"]["new_revision"], 3)

        sa, archive = self._req("GET", "/oilpress/archive")
        self.assertEqual(sa, 200)
        self.assertEqual(len(archive["retracted_shards"]), 1)
        self.assertEqual(len(archive["committed_shards"]), 1)
        self.assertTrue(any(c["recipe_ver"] == r2["receipt"]["recipe_ver"] for c in archive["calibrations"]))


if __name__ == "__main__":
    unittest.main()
