from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from walnut_press_eq.cake_gradient import PressRidgeModel
from walnut_press_eq.pipeline import WalnutPressOrchestrator
from walnut_press_eq.press_archive import ArchiveConflictError, PressArchiveService


def _batch_req(
    batch_id: str, shard_id: str, recipe_ver: str, idem: str, rev: int, records: list[dict]
) -> dict:
    return {
        "batch_id": batch_id,
        "shard_id": shard_id,
        "recipe_ver": recipe_ver,
        "idempotency_key": idem,
        "expected_revision": rev,
        "records": records,
    }


class TestPressArchive(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "press_test.sqlite3"

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_wal_persistence_across_reopen(self) -> None:
        orch = WalnutPressOrchestrator(db_path=self.db_path)
        rev = orch.run_demo()["receipt"]["revision_no"]
        orch.close()
        reopened = WalnutPressOrchestrator(db_path=self.db_path)
        try:
            snap = reopened.archive_state()
            self.assertEqual(snap["latest_revision"], rev)
            self.assertEqual(len(snap["committed_shards"]), 1)
            self.assertEqual(reopened.current_model.step_count, 1)
        finally:
            reopened.close()

    def test_idempotent_commit_replay_does_not_double_step(self) -> None:
        orch = WalnutPressOrchestrator(db_path=self.db_path)
        try:
            payload = _batch_req("BP-IDEM-1", "SHARD-IDEM-1", orch.active_recipe_ver, "idem-key-001", 0, orch.build_demo_records()[:6])
            first, second = orch.align_batch(payload), orch.align_batch(payload)
            self.assertFalse(first["receipt"]["replayed"])
            self.assertTrue(second["receipt"]["replayed"])
            self.assertEqual(first["receipt"]["revision_no"], second["receipt"]["revision_no"])
            self.assertEqual(orch.current_model.step_count, 1)
        finally:
            orch.close()

    def test_idempotency_key_conflict_on_mutated_payload(self) -> None:
        orch = WalnutPressOrchestrator(db_path=self.db_path)
        try:
            recs = orch.build_demo_records()
            orch.align_batch(_batch_req("BP-CONF-1", "SHARD-CONF-1", orch.active_recipe_ver, "same-idem-key", 0, recs[:4]))
            with self.assertRaises(ArchiveConflictError) as ctx:
                orch.align_batch(_batch_req("BP-CONF-1", "SHARD-CONF-1", orch.active_recipe_ver, "same-idem-key", 1, recs[4:8]))
            self.assertEqual(ctx.exception.code, "idempotency_payload_mismatch")
        finally:
            orch.close()

    def test_optimistic_lock_rejects_stale_revision(self) -> None:
        orch = WalnutPressOrchestrator(db_path=self.db_path)
        try:
            recs = orch.build_demo_records()
            orch.align_batch(_batch_req("BP-OPT-1", "SHARD-OPT-1", orch.active_recipe_ver, "opt-key-1", 0, recs[:5]))
            with self.assertRaises(ArchiveConflictError) as ctx:
                orch.align_batch(_batch_req("BP-OPT-2", "SHARD-OPT-2", orch.active_recipe_ver, "opt-key-2", 0, recs[5:10]))
            self.assertEqual(ctx.exception.code, "optimistic_lock_conflict")
        finally:
            orch.close()

    def test_retract_shard_rolls_back_to_exact_clean_state(self) -> None:
        recs = WalnutPressOrchestrator(":memory:").build_demo_records()
        orch_ref, orch_test = WalnutPressOrchestrator(":memory:"), WalnutPressOrchestrator(db_path=self.db_path)
        try:
            ref_res = orch_ref.align_batch(_batch_req("BP-REF", "SHARD-CLEAN", orch_ref.active_recipe_ver, "ref-clean", 0, recs[:6]))
            first = orch_test.align_batch(_batch_req("BP-T1", "SHARD-CLEAN", orch_test.active_recipe_ver, "t-clean", 0, recs[:6]))
            second = orch_test.align_batch(_batch_req("BP-T2", "SHARD-LATE-FAULT", orch_test.active_recipe_ver, "t-fault", first["receipt"]["revision_no"], recs[6:]))
            retracted = orch_test.retract_shard("SHARD-LATE-FAULT", "late_drift_detected", second["receipt"]["revision_no"])
            self.assertEqual(retracted["retraction"]["remaining_shards"], 1)
            rebuilt_model = PressRidgeModel.from_dict(retracted["latest_checkpoint"]["model_payload"])
            ref_model = PressRidgeModel.from_dict(ref_res["model"])
            for band in ref_model.band_biases:
                self.assertAlmostEqual(rebuilt_model.band_biases[band], ref_model.band_biases[band], places=12)
                for wa, wb in zip(rebuilt_model.band_weights[band], ref_model.band_weights[band]):
                    self.assertAlmostEqual(wa, wb, places=12)
        finally:
            orch_ref.close()
            orch_test.close()

    def test_retract_nonexistent_or_double_retract_fails(self) -> None:
        orch = WalnutPressOrchestrator(db_path=self.db_path)
        try:
            orch.run_demo()
            with self.assertRaises(KeyError):
                orch.retract_shard("SHARD-MISSING", "missing")
            orch.retract_shard("SHARD-DEMO-PLANT", "faulty")
            with self.assertRaises(ArchiveConflictError) as ctx:
                orch.retract_shard("SHARD-DEMO-PLANT", "duplicate_retract")
            self.assertEqual(ctx.exception.code, "shard_already_retracted")
        finally:
            orch.close()

    def test_direct_archive_recipe_registration_and_switching(self) -> None:
        archive = PressArchiveService(db_path=self.db_path)
        try:
            self.assertTrue(archive.register_recipe("v-100", ridge_lambda=0.05, activate=True).active)
            self.assertTrue(archive.register_recipe("v-200", ridge_lambda=0.12, activate=True).active)
            self.assertEqual(archive.get_active_recipe().recipe_ver, "v-200")
            self.assertFalse(archive.get_recipe("v-100").active)
            with self.assertRaises(ArchiveConflictError):
                archive.get_recipe("v-unknown")
        finally:
            archive.close()


if __name__ == "__main__":
    unittest.main()
