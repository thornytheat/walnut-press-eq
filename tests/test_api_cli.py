from __future__ import annotations

import io
import json
import threading
import unittest
from contextlib import redirect_stdout
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from walnut_press_eq.cli import run_cli
from walnut_press_eq.http_api import create_server


class TestApiAndCli(unittest.TestCase):
    def setUp(self) -> None:
        self.server = create_server(host="127.0.0.1", port=0, db_path=":memory:", quiet=True)
        self.base_url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.thread = threading.Thread(
            target=self.server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
        )
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.server.orchestrator.close()
        self.thread.join(timeout=2)

    def _req(self, method: str, path: str, body: dict | None = None) -> tuple[int, dict]:
        data = None if body is None else json.dumps(body).encode("utf-8")
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req = Request(f"{self.base_url}{path}", data=data, headers=headers, method=method)
        try:
            with urlopen(req, timeout=5) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except HTTPError as err:
            return err.code, json.loads(err.read().decode("utf-8"))

    def test_healthz_and_routes_endpoints(self) -> None:
        status_h, body_h = self._req("GET", "/healthz")
        self.assertEqual(status_h, 200)
        self.assertEqual(body_h["status"], "ok")
        self.assertEqual(body_h["service"], "walnut_press_eq")
        status_r, body_r = self._req("GET", "/routes")
        self.assertEqual(status_r, 200)
        paths = {r["path"] for r in body_r["routes"]}
        self.assertTrue({"/oilpress/batches/align", "/oilpress/archive", "/oilpress/shards/retract", "/oilpress/rules"} <= paths)

    def test_align_archive_and_retract_http_workflow(self) -> None:
        records = self.server.orchestrator.build_demo_records()
        s1, r1 = self._req("POST", "/oilpress/batches/align", {
            "batch_id": "HTTP-BP-1", "shard_id": "HTTP-SHARD-1", "idempotency_key": "http-idem-1",
            "expected_revision": 0, "micro_batch_size": 3, "verify_parity": True, "records": records[:6],
        })
        self.assertEqual(s1, 200)
        self.assertTrue(r1["parity"]["passed"])
        self.assertEqual(r1["receipt"]["revision_no"], 1)

        s2, r2 = self._req("POST", "/oilpress/batches/align", {
            "batch_id": "HTTP-BP-2", "shard_id": "HTTP-SHARD-2", "idempotency_key": "http-idem-2",
            "expected_revision": 1, "records": records[6:],
        })
        self.assertEqual(s2, 200)
        self.assertEqual(r2["receipt"]["revision_no"], 2)

        sa, arch = self._req("GET", "/oilpress/archive")
        self.assertEqual(sa, 200)
        self.assertEqual(len(arch["committed_shards"]), 2)

        sr, ret = self._req("POST", "/oilpress/shards/retract", {"shard_id": "HTTP-SHARD-2", "reason": "sensor_drift", "expected_revision": 2})
        self.assertEqual(sr, 200)
        self.assertEqual(ret["retraction"]["new_revision"], 3)
        self.assertEqual(ret["retraction"]["remaining_shards"], 1)

    def test_http_conflict_and_validation_status_codes(self) -> None:
        self.assertEqual(self._req("POST", "/oilpress/batches/align", {"batch_id": ""})[0], 400)
        records = self.server.orchestrator.build_demo_records()[:4]
        sc, bc = self._req("POST", "/oilpress/batches/align", {
            "batch_id": "HTTP-STALE", "shard_id": "SHARD-STALE", "idempotency_key": "stale-1",
            "expected_revision": 99, "records": records,
        })
        self.assertEqual(sc, 409)
        self.assertEqual(bc["error"], "optimistic_lock_conflict")
        self.assertEqual(self._req("POST", "/oilpress/shards/retract", {"shard_id": "NONE"})[0], 404)

    def test_http_rules_registration_and_switch(self) -> None:
        status, body = self._req("POST", "/oilpress/rules", {
            "recipe_ver": "press-v2026.09", "ridge_lambda": 0.12, "learning_rate": 0.035, "max_grad_norm": 3.0, "activate": True,
        })
        self.assertEqual(status, 200)
        self.assertEqual(body["active_model_recipe"], "press-v2026.09")
        self.assertEqual(body["version_reset_count"], 1)
        self.assertEqual(body["accumulator_samples_after_switch"], 0)

    def test_cli_demo_outputs_valid_json(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = run_cli(["demo"])
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertEqual(parsed["command"], "demo")
        self.assertTrue(parsed["five_state_parity"]["passed"])
        self.assertEqual(parsed["intake"]["cavity_masked"], 1)

    def test_cli_bench_outputs_metrics(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = run_cli(["bench", "--runs", "20", "--pack-size", "16"])
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertEqual(parsed["command"], "bench")
        self.assertEqual(parsed["runs"], 20)
        self.assertGreater(parsed["throughput_records_per_sec"], 0.0)
        self.assertGreater(parsed["peak_kb"], 0.0)

    def test_cli_fault_replay_outputs_recovery_summary(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = run_cli(["fault-replay"])
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertEqual(parsed["command"], "fault-replay")
        self.assertTrue(parsed["parity_passed"])
        self.assertTrue(parsed["idempotent_replayed"])
        self.assertEqual(parsed["fault_isolated_count"], 1)
        self.assertEqual(parsed["remaining_shards_after_retract"], 1)
        self.assertEqual(parsed["upgraded_recipe"], "press-v2026.05")


if __name__ == "__main__":
    unittest.main()
