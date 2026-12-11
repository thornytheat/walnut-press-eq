from __future__ import annotations

import math
import time
import tracemalloc
from typing import Sequence

from ..auger_reduce.service import AugerReduceService
from ..cake_gradient.contracts import BAND_NAMES, PressRidgeModel
from ..cake_gradient.service import CakeGradientService
from ..expeller_guard.contracts import GuardVerdict
from ..expeller_guard.service import ExpellerGuardService
from ..kernel_intake.contracts import PressTelemetryRow, PressWindowSpec
from ..kernel_intake.service import KernelIntakeService
from ..oil_standard.contracts import NutScalerProfile, ScaledChamberVector
from ..oil_standard.service import OilStandardService
from .contracts import BenchmarkMetrics, FiveStateParityReport, ModeOutcome, ResidualAuditReport


class ResidualEvalService:
    def __init__(
        self,
        intake: KernelIntakeService | None = None,
        standard: OilStandardService | None = None,
        guard: ExpellerGuardService | None = None,
        reducer: AugerReduceService | None = None,
        gradient: CakeGradientService | None = None,
    ) -> None:
        self._intake = intake or KernelIntakeService()
        self._standard = standard or OilStandardService()
        self._guard = guard or ExpellerGuardService()
        self._reducer = reducer or AugerReduceService()
        self._gradient = gradient or CakeGradientService()

    def reconcile_residuals(
        self, pre_model: PressRidgeModel, post_model: PressRidgeModel,
        vectors: Sequence[ScaledChamberVector], verdicts: Sequence[GuardVerdict],
    ) -> ResidualAuditReport:
        if len(vectors) != len(verdicts):
            raise ValueError("vectors and verdicts length mismatch")
        valid_count = masked_count = isolated_count = 0
        weights, pre_abs, post_abs, pre_sq, post_sq, post_signed = [], [], [], [], [], []
        pre_max = post_max = 0.0
        for vec, verdict in sorted(zip(vectors, verdicts), key=lambda item: item[0].canonical_key):
            if not vec.active_press or verdict.status == "masked":
                masked_count += 1
            elif verdict.weight <= 0.0 or verdict.status == "isolated":
                isolated_count += 1
            else:
                valid_count += 1
                w = float(verdict.weight)
                pe = self._gradient.predict_residual_oil(pre_model, vec) - vec.residual_oil_pct
                qe = self._gradient.predict_residual_oil(post_model, vec) - vec.residual_oil_pct
                weights.append(w)
                pre_abs.append(w * abs(pe))
                post_abs.append(w * abs(qe))
                pre_sq.append(w * pe * pe)
                post_sq.append(w * qe * qe)
                post_signed.append(w * qe)
                pre_max, post_max = max(pre_max, abs(pe)), max(post_max, abs(qe))
        total_w = math.fsum(weights)
        if valid_count == 0 or total_w <= 0.0:
            return ResidualAuditReport(post_model.recipe_ver, 0, masked_count, isolated_count, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, False)
        pre_rmse, post_rmse = math.sqrt(math.fsum(pre_sq) / total_w), math.sqrt(math.fsum(post_sq) / total_w)
        return ResidualAuditReport(
            post_model.recipe_ver, valid_count, masked_count, isolated_count, total_w,
            math.fsum(pre_abs) / total_w, math.fsum(post_abs) / total_w, pre_rmse, post_rmse,
            pre_max, post_max, math.fsum(post_signed) / total_w, post_rmse <= pre_rmse + 1e-12,
        )

    def _run_chunked_mode(
        self, mode_name: str, raw_rows: Sequence[PressTelemetryRow], recipe_ver: str,
        profile: NutScalerProfile, base_model: PressRidgeModel, window: PressWindowSpec | None,
        micro_batch_size: int | None, sharded_by_expeller: bool = False,
    ) -> ModeOutcome:
        slots, _ = self._intake.ingest_rows(raw_rows, window=window)
        if sharded_by_expeller:
            shard_map = self._intake.partition_by_expeller(slots, f"EVAL-{mode_name}", micro_batch_size)
            packs, merged_acc = [], self._gradient.create_accumulator(recipe_ver, base_model.dim)
            for shard_id in sorted(shard_map):
                local_packs, local_acc = [], self._gradient.create_accumulator(recipe_ver, base_model.dim)
                for mb in shard_map[shard_id]:
                    vecs = self._standard.transform_slots(mb.slots, profile)
                    verdicts, _ = self._guard.evaluate_shard(shard_id, vecs)
                    local_packs.append(self._reducer.reduce_vectors(vecs, verdicts, shard_id, recipe_ver))
                    local_acc = self._gradient.accumulate_micro_batch(base_model, local_acc, vecs, verdicts)
                packs.append(self._reducer.merge_many(local_packs, recipe_ver, shard_id))
                merged_acc = self._gradient.merge_accumulators(merged_acc, local_acc)
        else:
            step = max(1, len(slots) if micro_batch_size is None else micro_batch_size)
            packs, merged_acc = [], self._gradient.create_accumulator(recipe_ver, base_model.dim)
            for mb in self._intake.slice_micro_batches(slots, step, f"EVAL-{mode_name}", f"SHARD-{mode_name}"):
                vecs = self._standard.transform_slots(mb.slots, profile)
                verdicts, _ = self._guard.evaluate_shard(mb.shard_id, vecs)
                packs.append(self._reducer.reduce_vectors(vecs, verdicts, f"{mb.shard_id}-{mb.micro_index}", recipe_ver))
                merged_acc = self._gradient.accumulate_micro_batch(base_model, merged_acc, vecs, verdicts)

        summary = self._reducer.finalize_summary(self._reducer.merge_many(packs, recipe_ver, f"MERGED-{mode_name}"))
        stepped_model, _, _ = self._gradient.apply_accumulated_step(base_model, merged_acc)
        return ModeOutcome(
            mode_name, summary.active_count, summary.total_weight, summary.target_mean, summary.target_variance,
            summary.feature_means, summary.feature_variances, stepped_model.band_weights, stepped_model.band_biases,
        )

    def verify_five_state_equivalence(
        self, raw_rows: Sequence[PressTelemetryRow], recipe_ver: str, window: PressWindowSpec | None = None,
        micro_batch_size: int = 4, shuffle_seed: int = 1409, tolerance: float = 1e-11,
        initial_model: PressRidgeModel | None = None, profile: NutScalerProfile | None = None,
    ) -> FiveStateParityReport:
        base_slots, _ = self._intake.ingest_rows(raw_rows, window=window)
        active_profile = self._standard.fit_profile(base_slots, recipe_ver) if profile is None else profile
        base_model = self._gradient.init_model(recipe_ver) if initial_model is None else initial_model
        shuffled = self._intake.permute_rows(raw_rows, seed=shuffle_seed)
        modes = {
            "single_record": self._run_chunked_mode("single_record", raw_rows, recipe_ver, active_profile, base_model, window, 1),
            "micro_batch": self._run_chunked_mode("micro_batch", raw_rows, recipe_ver, active_profile, base_model, window, max(2, micro_batch_size)),
            "full_batch": self._run_chunked_mode("full_batch", raw_rows, recipe_ver, active_profile, base_model, window, None),
            "shuffled_order": self._run_chunked_mode("shuffled_order", shuffled, recipe_ver, active_profile, base_model, window, 3),
            "multi_shard_merge": self._run_chunked_mode("multi_shard_merge", shuffled, recipe_ver, active_profile, base_model, window, 2, True),
        }
        ref = modes["full_batch"]
        max_mean = max_var = max_weight = max_bias = 0.0
        for name, out in modes.items():
            if name == "full_batch":
                continue
            max_mean = max(max_mean, abs(out.target_mean - ref.target_mean), *(abs(a - b) for a, b in zip(out.feature_means, ref.feature_means)))
            max_var = max(max_var, abs(out.target_variance - ref.target_variance), *(abs(a - b) for a, b in zip(out.feature_variances, ref.feature_variances)))
            for band in BAND_NAMES:
                max_bias = max(max_bias, abs(out.band_biases[band] - ref.band_biases[band]))
                max_weight = max(max_weight, *(abs(a - b) for a, b in zip(out.band_weights[band], ref.band_weights[band])))
        passed = max(max_mean, max_var, max_weight, max_bias) <= tolerance
        return FiveStateParityReport(recipe_ver, passed, tolerance, max_mean, max_var, max_weight, max_bias, tuple(modes), modes)

    def _build_synthetic_pack(self, pack_size: int) -> list[PressTelemetryRow]:
        expellers, cultivars = ("EX-01", "EX-02", "EX-03"), ("standard_yangbi", "yunnan_thin", "aksu_paper", "mountain_roast")
        rows: list[PressTelemetryRow] = []
        for idx in range(pack_size):
            cult = cultivars[idx % 4]
            is_thin = cult in ("yunnan_thin", "aksu_paper")
            temp_c, gap = 78.0 + (idx % 11) * 3.1, 1.15 + (idx % 5) * 0.22
            cake_oil = (13.8 if is_thin else 8.1) + 0.25 * (gap - 1.2) - 0.018 * (temp_c - 85.0)
            rows.append(
                PressTelemetryRow(
                    f"BENCH-{idx:05d}", expellers[idx % 3], (idx % 4) + 1, 1710000000000 + idx * 1000, idx // 4,
                    cult, idx % 17 != 16, 4.6 + (idx % 7) * 0.45, temp_c, 20.0 + (idx % 6) * 2.5,
                    gap, 310.0 + (idx % 9) * 14.0, 70.2 if is_thin else 62.8 + (idx % 4) * 0.6, cake_oil,
                )
            )
        return rows

    def _execute_single_bench_cycle(
        self, rows: Sequence[PressTelemetryRow], profile: NutScalerProfile, model: PressRidgeModel
    ) -> None:
        slots, _ = self._intake.ingest_rows(rows)
        vecs = self._standard.transform_slots(slots, profile)
        verdicts, _ = self._guard.evaluate_shard("BENCH", vecs)
        self._reducer.finalize_summary(self._reducer.reduce_vectors(vecs, verdicts, "BENCH", model.recipe_ver))
        acc = self._gradient.accumulate_micro_batch(model, self._gradient.create_accumulator(model.recipe_ver, model.dim), vecs, verdicts)
        self._gradient.apply_accumulated_step(model, acc)

    def run_benchmark(self, runs: int = 600, pack_size: int = 32) -> BenchmarkMetrics:
        if runs <= 0 or pack_size <= 0:
            raise ValueError("runs and pack_size must be positive integers")
        rows = self._build_synthetic_pack(pack_size)
        profile = self._standard.fit_profile(self._intake.ingest_rows(rows)[0], "bench-v1")
        model = self._gradient.init_model("bench-v1")
        latencies_ms: list[float] = []
        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        else:
            tracemalloc.reset_peak()
        total_start = time.perf_counter()
        for _ in range(runs):
            t0 = time.perf_counter()
            self._execute_single_bench_cycle(rows, profile, model)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        elapsed_s = time.perf_counter() - total_start
        _, peak_bytes = tracemalloc.get_traced_memory()
        if not was_tracing:
            tracemalloc.stop()
        probe_rounds = min(40, max(10, runs // 10))
        double_rows = self._build_synthetic_pack(pack_size * 2)
        t1 = time.perf_counter()
        for _ in range(probe_rounds):
            self._execute_single_bench_cycle(rows, profile, model)
        dt1 = max(time.perf_counter() - t1, 1e-9)
        t2 = time.perf_counter()
        for _ in range(probe_rounds):
            self._execute_single_bench_cycle(double_rows, profile, model)
        scaling_ratio = ((time.perf_counter() - t2) / 2.0) / dt1
        latencies_ms.sort()
        total_records = runs * pack_size
        return BenchmarkMetrics(
            runs, pack_size, total_records, elapsed_s * 1000.0, total_records / max(elapsed_s, 1e-9),
            latencies_ms[int(0.50 * (len(latencies_ms) - 1))], latencies_ms[int(0.95 * (len(latencies_ms) - 1))],
            peak_bytes / 1024.0, scaling_ratio,
        )
