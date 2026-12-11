from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from .auger_reduce.contracts import ReducedPressSummary, ShardMomentPack
from .auger_reduce.service import AugerReduceService
from .cake_gradient.contracts import GradientAccumulator, PressRidgeModel
from .cake_gradient.service import CakeGradientService
from .expeller_guard.service import ExpellerGuardService
from .kernel_intake.contracts import PressWindowSpec
from .kernel_intake.service import KernelIntakeService
from .oil_standard.contracts import NutScalerProfile
from .oil_standard.service import OilStandardService
from .press_archive.contracts import ShardCommitRow
from .press_archive.service import PressArchiveService
from .residual_eval.service import ResidualEvalService


class WalnutPressOrchestrator:
    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.intake = KernelIntakeService()
        self.standard = OilStandardService()
        self.guard = ExpellerGuardService()
        self.reducer = AugerReduceService()
        self.gradient = CakeGradientService()
        self.archive = PressArchiveService(db_path=db_path)
        self.evaluator = ResidualEvalService(
            self.intake, self.standard, self.guard, self.reducer, self.gradient
        )
        self._profiles: dict[str, NutScalerProfile] = {}
        self._model, self._accumulator = self._init_runtime_state()

    def close(self) -> None:
        self.archive.close()

    def _load_default_recipe_cfg(self) -> tuple[str, float, float, float]:
        cfg_path = Path(__file__).resolve().parents[2] / "config" / "expeller_lines.json"
        if cfg_path.is_file():
            try:
                data = json.loads(cfg_path.read_text(encoding="utf-8"))
                return (
                    str(data.get("default_recipe_ver", "press-v2026.04")),
                    float(data.get("default_ridge_lambda", 0.08)),
                    float(data.get("default_learning_rate", 0.045)),
                    float(data.get("max_grad_norm", 4.0)),
                )
            except (OSError, ValueError, TypeError):
                pass
        return ("press-v2026.04", 0.08, 0.045, 4.0)

    def _init_runtime_state(self) -> tuple[PressRidgeModel, GradientAccumulator]:
        active = self.archive.get_active_recipe()
        if active is None:
            ver, r_lam, lr, max_gn = self._load_default_recipe_cfg()
            active = self.archive.register_recipe(ver, r_lam, lr, max_gn, activate=True)
        if active.scaler_payload and "axes" in active.scaler_payload:
            self._profiles[active.recipe_ver] = NutScalerProfile.from_dict(active.scaler_payload)
        ckpt = self.archive.latest_checkpoint(active.recipe_ver)
        model = (
            PressRidgeModel.from_dict(ckpt.model_payload)
            if ckpt is not None
            else self.gradient.init_model(
                active.recipe_ver, ridge_lambda=active.ridge_lambda,
                learning_rate=active.learning_rate, max_grad_norm=active.max_grad_norm,
            )
        )
        return model, self.gradient.create_accumulator(active.recipe_ver, model.dim)

    @property
    def active_recipe_ver(self) -> str:
        return self._model.recipe_ver

    @property
    def current_model(self) -> PressRidgeModel:
        return self._model

    def register_recipe(
        self,
        recipe_ver: str,
        ridge_lambda: float = 0.08,
        learning_rate: float = 0.045,
        max_grad_norm: float = 4.0,
        activate: bool = True,
    ) -> dict[str, Any]:
        if not recipe_ver or not recipe_ver.strip():
            raise ValueError("recipe_ver must be non-empty")
        row = self.archive.register_recipe(recipe_ver.strip(), ridge_lambda, learning_rate, max_grad_norm, activate=activate)
        if activate:
            self._model, self._accumulator = self.gradient.switch_recipe_version(
                self._model, self._accumulator, row.recipe_ver, row.ridge_lambda, row.learning_rate, row.max_grad_norm
            )
        return {
            "recipe": row.to_dict(),
            "active_model_recipe": self._model.recipe_ver,
            "version_reset_count": self._model.version_reset_count,
            "accumulator_samples_after_switch": self._accumulator.total_samples(),
        }

    def _profile_for_recipe(self, recipe_ver: str, slots: Sequence[Any]) -> NutScalerProfile:
        if recipe_ver in self._profiles:
            return self._profiles[recipe_ver]
        recipe_row = self.archive.get_recipe(recipe_ver)
        if recipe_row.scaler_payload and "axes" in recipe_row.scaler_payload:
            profile = NutScalerProfile.from_dict(recipe_row.scaler_payload)
            self._profiles[recipe_ver] = profile
            return profile
        profile = self.standard.fit_profile(slots, recipe_ver=recipe_ver)
        self._profiles[recipe_ver] = profile
        self.archive.register_recipe(
            recipe_row.recipe_ver, recipe_row.ridge_lambda, recipe_row.learning_rate,
            recipe_row.max_grad_norm, scaler_profile=profile, activate=recipe_row.active,
        )
        return profile

    def align_batch(self, payload: dict[str, Any]) -> dict[str, Any]:
        batch_id = str(payload.get("batch_id", "")).strip()
        shard_id = str(payload.get("shard_id", "")).strip()
        idempotency_key = str(payload.get("idempotency_key", "")).strip()
        raw_records = payload.get("records")
        if not batch_id or not shard_id or not idempotency_key:
            raise ValueError("batch_id, shard_id, and idempotency_key are required")
        if not isinstance(raw_records, list) or not raw_records:
            raise ValueError("records must be a non-empty list")

        recipe_ver = str(payload.get("recipe_ver") or self._model.recipe_ver).strip()
        recipe_row = self.archive.get_recipe(recipe_ver)
        if recipe_ver != self._model.recipe_ver:
            self._model, self._accumulator = self.gradient.switch_recipe_version(
                self._model, self._accumulator, recipe_ver,
                recipe_row.ridge_lambda, recipe_row.learning_rate, recipe_row.max_grad_norm,
            )

        window_cfg = payload.get("window")
        window = PressWindowSpec(int(window_cfg["start_ms"]), int(window_cfg["end_ms"])) if isinstance(window_cfg, dict) else None
        micro_size = int(payload.get("micro_batch_size", 4))
        expected_rev = None if payload.get("expected_revision") is None else int(payload["expected_revision"])

        slots, base_intake = self.intake.ingest_rows(raw_records, window=window)
        micro_batches = self.intake.slice_micro_batches(slots, micro_size, batch_id, shard_id)
        intake_report = self.intake.build_split_report(base_intake, micro_batches)
        profile = self._profile_for_recipe(recipe_ver, slots)

        pre_model = self._model
        mb_packs: list[ShardMomentPack] = []
        acc = self.gradient.create_accumulator(recipe_ver, pre_model.dim)
        all_vectors, all_verdicts = [], []

        for mb in micro_batches:
            vecs = self.standard.transform_slots(mb.slots, profile)
            verdicts, _ = self.guard.evaluate_shard(shard_id, vecs)
            all_vectors.extend(vecs)
            all_verdicts.extend(verdicts)
            mb_packs.append(self.reducer.reduce_vectors(vecs, verdicts, f"{shard_id}-{mb.micro_index}", recipe_ver))
            acc = self.gradient.accumulate_micro_batch(pre_model, acc, vecs, verdicts)

        merged_pack = self.reducer.merge_many(mb_packs, recipe_ver, shard_id)
        summary = self.reducer.finalize_summary(merged_pack)
        _, guard_decision = self.guard.evaluate_shard(shard_id, all_vectors)
        scale_audit = self.standard.audit_scaling(all_vectors, profile)
        post_model, step_outcome, fresh_acc = self.gradient.apply_accumulated_step(pre_model, acc)

        receipt = self.archive.commit_shard_checkpoint(
            batch_id, shard_id, recipe_ver, idempotency_key, expected_rev,
            merged_pack, post_model, summary, [slot.row.to_dict() for slot in slots],
        )
        if receipt.replayed:
            ckpt = self.archive.latest_checkpoint(recipe_ver)
            if ckpt is not None:
                post_model = PressRidgeModel.from_dict(ckpt.model_payload)
        else:
            self._model, self._accumulator = post_model, fresh_acc

        residual_audit = self.evaluator.reconcile_residuals(pre_model, post_model, all_vectors, all_verdicts)
        result: dict[str, Any] = {
            "receipt": receipt.to_dict(),
            "intake": intake_report.to_dict(),
            "scale_audit": scale_audit.to_dict(),
            "guard_decision": guard_decision.to_dict(),
            "summary": summary.to_dict(),
            "step_outcome": step_outcome.to_dict(),
            "residual_audit": residual_audit.to_dict(),
            "model": post_model.to_dict(),
        }
        if payload.get("verify_parity", False):
            rows = [self.intake.coerce_row(item) for item in raw_records]
            result["parity"] = self.evaluator.verify_five_state_equivalence(
                rows, recipe_ver, window, micro_size, initial_model=pre_model, profile=profile
            ).to_dict()
        return result

    def _recompute_from_shards(
        self, recipe_ver: str, remaining_shards: list[ShardCommitRow]
    ) -> tuple[PressRidgeModel, ReducedPressSummary]:
        recipe_row = self.archive.get_recipe(recipe_ver)
        model = self.gradient.init_model(
            recipe_ver, ridge_lambda=recipe_row.ridge_lambda,
            learning_rate=recipe_row.learning_rate, max_grad_norm=recipe_row.max_grad_norm,
        )
        if not remaining_shards:
            return model, self.reducer.finalize_summary(self.reducer.empty_pack("ROLLBACK-EMPTY", recipe_ver, model.dim))

        packs: list[ShardMomentPack] = []
        for shard in sorted(remaining_shards, key=lambda s: (s.created_at, s.shard_id)):
            slots, _ = self.intake.ingest_rows(shard.records_payload)
            vecs = self.standard.transform_slots(slots, self._profile_for_recipe(recipe_ver, slots))
            verdicts, _ = self.guard.evaluate_shard(shard.shard_id, vecs)
            packs.append(self.reducer.reduce_vectors(vecs, verdicts, shard.shard_id, recipe_ver))
            acc = self.gradient.accumulate_micro_batch(
                model, self.gradient.create_accumulator(recipe_ver, model.dim), vecs, verdicts
            )
            model, _, _ = self.gradient.apply_accumulated_step(model, acc)

        merged = self.reducer.merge_many(packs, recipe_ver, "ROLLBACK-MERGED")
        return model, self.reducer.finalize_summary(merged)

    def retract_shard(
        self, shard_id: str, reason: str = "late_expeller_fault", expected_revision: int | None = None
    ) -> dict[str, Any]:
        outcome = self.archive.retract_shard(shard_id, reason, self._recompute_from_shards, expected_revision)
        ckpt = self.archive.latest_checkpoint(outcome.recipe_ver)
        if ckpt is not None:
            self._model = PressRidgeModel.from_dict(ckpt.model_payload)
            self._accumulator = self.gradient.create_accumulator(self._model.recipe_ver, self._model.dim)
        return {"retraction": outcome.to_dict(), "latest_checkpoint": None if ckpt is None else ckpt.to_dict()}

    def archive_state(self) -> dict[str, Any]:
        return self.archive.snapshot().to_dict()

    def build_demo_records(self) -> list[dict[str, Any]]:
        base_ms = 1712000000000
        keys = (
            "sample_uid", "expeller_id", "chamber_zone", "batch_seq", "cultivar", "cavity_mask",
            "moisture_pct", "barrel_temp_c", "auger_rpm", "cake_gap_mm", "feed_kg_hr", "oil_content_pct", "residual_oil_pct",
        )
        specs = (
            ("DEMO-01", "EX-01", 1, 0, "standard_yangbi", True, 5.1, 88.0, 24.0, 1.20, 340.0, 63.2, 8.05),
            ("DEMO-02", "EX-01", 2, 0, "standard_yangbi", True, 5.8, 92.5, 25.5, 1.35, 355.0, 63.8, 8.42),
            ("DEMO-03", "EX-01", 3, 1, "yunnan_thin", True, 4.4, 86.0, 22.0, 1.50, 390.0, 71.2, 14.60),
            ("DEMO-04", "EX-02", 1, 0, "aksu_paper", True, 4.7, 90.0, 23.0, 1.45, 375.0, 69.8, 13.95),
            ("DEMO-05", "EX-02", 2, 1, "mountain_roast", True, 6.4, 96.0, 27.0, 1.15, 330.0, 60.5, 7.65),
            ("DEMO-06", "EX-02", 3, 1, "standard_yangbi", False, 5.0, 82.0, 20.0, 1.25, 0.0, 63.0, 2.00),
            ("DEMO-07", "EX-03", 1, 0, "standard_yangbi", True, 4.9, 94.0, 26.0, 1.10, 410.0, 64.1, 7.80),
            ("DEMO-08", "EX-03", 2, 1, "yunnan_thin", True, 4.2, 84.5, 21.5, 1.55, 425.0, 70.6, 15.10),
            ("DEMO-09", "EX-03", 3, 1, "mountain_roast", True, 6.9, 101.0, 28.0, 1.05, 400.0, 61.0, 7.25),
            ("DEMO-10", "EX-01", 4, 2, "standard_yangbi", True, 5.4, 91.0, 24.5, 1.30, 350.0, 63.5, 8.20),
            ("DEMO-11", "EX-02", 4, 2, "aksu_paper", True, 4.6, 89.0, 22.5, 1.40, 385.0, 69.4, 13.70),
            ("DEMO-12", "EX-03", 4, 2, "standard_yangbi", True, 5.3, 93.0, 25.0, 1.22, 415.0, 63.9, 7.95),
        )
        return [{**dict(zip(keys, item)), "press_epoch_ms": base_ms + idx * 1500} for idx, item in enumerate(specs)]

    def run_demo(self) -> dict[str, Any]:
        return self.align_batch(
            {
                "batch_id": "BP-DEMO-01", "shard_id": "SHARD-DEMO-PLANT", "recipe_ver": self.active_recipe_ver,
                "idempotency_key": "demo-idem-01", "expected_revision": self.archive.latest_revision(),
                "micro_batch_size": 4, "verify_parity": True, "records": self.build_demo_records(),
            }
        )

    def run_fault_replay(self) -> dict[str, Any]:
        clean = self.build_demo_records()
        first = self.align_batch(
            {
                "batch_id": "BP-REPLAY-01", "shard_id": "SHARD-EX01-CLEAN", "recipe_ver": self.active_recipe_ver,
                "idempotency_key": "replay-clean-01", "expected_revision": self.archive.latest_revision(),
                "micro_batch_size": 3, "verify_parity": True, "records": clean[:6],
            }
        )
        replay = self.align_batch(
            {
                "batch_id": "BP-REPLAY-01", "shard_id": "SHARD-EX01-CLEAN", "recipe_ver": self.active_recipe_ver,
                "idempotency_key": "replay-clean-01", "expected_revision": first["receipt"]["revision_no"],
                "micro_batch_size": 3, "records": clean[:6],
            }
        )
        faulty = list(clean[6:]) + [
            {
                "sample_uid": "FAULT-SPIKE-99", "expeller_id": "EX-03", "chamber_zone": 2,
                "press_epoch_ms": 1712000099000, "batch_seq": 9, "cultivar": "standard_yangbi",
                "cavity_mask": True, "moisture_pct": -999.0, "barrel_temp_c": 265.0, "auger_rpm": 0.4,
                "cake_gap_mm": 1.2, "feed_kg_hr": 380.0, "oil_content_pct": 63.0, "residual_oil_pct": 41.5,
            }
        ]
        second = self.align_batch(
            {
                "batch_id": "BP-REPLAY-02", "shard_id": "SHARD-EX03-FAULTY", "recipe_ver": self.active_recipe_ver,
                "idempotency_key": "replay-faulty-02", "expected_revision": first["receipt"]["revision_no"],
                "micro_batch_size": 3, "records": faulty,
            }
        )
        retracted = self.retract_shard("SHARD-EX03-FAULTY", "thermocouple_fly_point_and_jam", second["receipt"]["revision_no"])
        offset_stats = self.reducer.reduce_scalar_series([1e9 + 1.0, 1e9 + 2.0, 1e9 + 3.0, 1e9 + 4.0, 1e9 + 5.0])
        upgrade = self.register_recipe("press-v2026.05", 0.1, 0.04, 3.5, True)
        return {
            "clean_commit_revision": first["receipt"]["revision_no"],
            "parity_passed": first["parity"]["passed"],
            "idempotent_replayed": replay["receipt"]["replayed"],
            "fault_isolated_count": second["guard_decision"]["isolated_count"],
            "long_tail_preserved_count": (
                first["guard_decision"]["long_tail_preserved_count"] + second["guard_decision"]["long_tail_preserved_count"]
            ),
            "retracted_to_revision": retracted["retraction"]["new_revision"],
            "remaining_shards_after_retract": retracted["retraction"]["remaining_shards"],
            "high_offset_variance": offset_stats.variance,
            "upgraded_recipe": upgrade["active_model_recipe"],
            "version_reset_count": upgrade["version_reset_count"],
        }

    def run_benchmark(self, runs: int = 600, pack_size: int = 32) -> dict[str, Any]:
        return self.evaluator.run_benchmark(runs=runs, pack_size=pack_size).to_dict()
