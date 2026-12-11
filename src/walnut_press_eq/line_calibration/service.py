"""Robust, evidence-gated whole-line calibration governance.

The governor is deliberately deterministic: given the same set of committed
shard ledgers it always derives the same clean calibration profile and the same
readiness decision, independent of arrival order, micro-batch slicing or the
order in which shards were retried.  It only depends on the public intake /
standard / guard services, so the existing five-state reduction equivalence is
untouched.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from ..expeller_guard.contracts import GuardVerdict
from ..expeller_guard.service import ExpellerGuardService
from ..kernel_intake.contracts import ChamberSlot, PressWindowSpec
from ..kernel_intake.service import KernelIntakeService
from ..oil_standard.contracts import NutScalerProfile, ScaledChamberVector
from ..oil_standard.service import OilStandardService
from ..press_archive.contracts import ShardCommitRow
from .contracts import (
    CALIBRATION_STATUS_EMPTY,
    CALIBRATION_STATUS_LINE_READY,
    CALIBRATION_STATUS_PROVISIONAL,
    CalibrationGateConfig,
    CalibrationReadiness,
    LineCalibrationState,
    hash_evidence,
)


@dataclass(frozen=True)
class CalibrationBundle:
    state: LineCalibrationState
    slots: tuple[ChamberSlot, ...]
    vectors: tuple[ScaledChamberVector, ...]
    verdicts: tuple[GuardVerdict, ...]
    clean_slots: tuple[ChamberSlot, ...]


def load_gate_config() -> CalibrationGateConfig:
    """Load threshold overrides from config/expeller_lines.json when present."""

    cfg_path = Path(__file__).resolve().parents[3] / "config" / "expeller_lines.json"
    if cfg_path.is_file():
        try:
            data = json.loads(cfg_path.read_text(encoding="utf-8"))
            return CalibrationGateConfig.from_dict(data.get("calibration_gate"))
        except (OSError, ValueError, TypeError):
            pass
    return CalibrationGateConfig()


class LineCalibrationService:
    """Derive and gate the line-wide scaler calibration from committed shards."""

    def __init__(
        self,
        intake: KernelIntakeService | None = None,
        standard: OilStandardService | None = None,
        guard: ExpellerGuardService | None = None,
        gate_config: CalibrationGateConfig | dict | None = None,
    ) -> None:
        self.intake = intake or KernelIntakeService()
        self.standard = standard or OilStandardService()
        self.guard = guard or ExpellerGuardService()
        if gate_config is None:
            self.gate = load_gate_config()
        elif isinstance(gate_config, CalibrationGateConfig):
            self.gate = gate_config
        else:
            self.gate = CalibrationGateConfig.from_dict(gate_config)

    @property
    def config(self) -> CalibrationGateConfig:
        return self.gate

    def collect_shard_slots(self, shards: Sequence[ShardCommitRow]) -> list[ChamberSlot]:
        """Re-ingest committed shard records in canonical ledger order.

        Each shard is replayed with the window it was originally aligned with so
        window-clipped rows never re-enter the clean calibration after a
        retraction/rebuild.
        """

        pooled: list[ChamberSlot] = []
        for shard in sorted(shards, key=lambda s: (s.created_at, s.shard_id)):
            window = None
            if shard.window_payload:
                try:
                    window = PressWindowSpec(
                        int(shard.window_payload["start_ms"]),
                        int(shard.window_payload["end_ms"]),
                    )
                except (KeyError, TypeError, ValueError):
                    window = None
            slots, _ = self.intake.ingest_rows(shard.records_payload, window=window)
            pooled.extend(slots)
        return pooled

    @staticmethod
    def _is_clean(slot: ChamberSlot, verdict: GuardVerdict | None) -> bool:
        return (
            slot.active_press
            and verdict is not None
            and verdict.status not in ("masked", "isolated")
            and float(verdict.weight) > 0.0
        )

    def derive_clean_profile(self, recipe_ver: str, slots: Sequence[ChamberSlot]) -> NutScalerProfile:
        """Derive a bootstrap profile from one not-yet-committed slot set.

        The preliminary scale only exists to produce guard vectors (the guard
        itself reads raw features); the returned profile is fit on the
        guard-passing clean slots, so an isolated fly point in the first
        single-machine report cannot move even the provisional baseline.
        """

        if not slots:
            return self.standard.fit_profile(slots, recipe_ver)
        preliminary = self.standard.fit_profile(slots, recipe_ver)
        preliminary_vectors = self.standard.transform_slots(slots, preliminary)
        verdicts, _ = self.guard.evaluate_shard("BOOTSTRAP-CALIBRATION", preliminary_vectors)
        clean_slots = tuple(
            slot for slot, verdict in zip(slots, verdicts) if self._is_clean(slot, verdict)
        )
        if clean_slots:
            return self.standard.fit_profile(clean_slots, recipe_ver)
        return preliminary

    def evaluate_readiness(
        self,
        slots: Sequence[ChamberSlot],
        verdicts: Sequence[GuardVerdict],
        source_shard_ids: Sequence[str],
        profile: NutScalerProfile | None = None,
    ) -> CalibrationReadiness:
        if len(slots) != len(verdicts):
            raise ValueError("slots and verdicts length mismatch")
        clean_pairs = [
            (slot, verdict)
            for slot, verdict in zip(slots, verdicts)
            if self._is_clean(slot, verdict)
        ]
        clean_count = len(clean_pairs)
        expellers = {slot.row.expeller_id for slot, _ in clean_pairs}
        weighted_total = math.fsum(float(verdict.weight) for _, verdict in clean_pairs)

        constant_columns: tuple[str, ...] = ()
        if profile is not None and self.gate.require_varied_columns:
            constant_columns = tuple(
                axis.name
                for axis in profile.axes
                if axis.name in self.gate.required_columns and axis.zero_variance
            )

        reasons: list[str] = []
        if clean_count == 0:
            reasons.append("no_clean_evidence")
        if len(expellers) < self.gate.min_expellers:
            reasons.append(
                f"single_expeller_coverage:expellers={len(expellers)}<min={self.gate.min_expellers}"
            )
        if clean_count < self.gate.min_clean_samples:
            reasons.append(
                f"insufficient_clean_samples:samples={clean_count}<min={self.gate.min_clean_samples}"
            )
        for name in constant_columns:
            reasons.append(f"constant_feature_column:{name}")

        ready = not reasons
        if clean_count == 0:
            status = CALIBRATION_STATUS_EMPTY
        elif ready:
            status = CALIBRATION_STATUS_LINE_READY
        else:
            status = CALIBRATION_STATUS_PROVISIONAL
        return CalibrationReadiness(
            ready=ready,
            status=status,
            expeller_count=len(expellers),
            clean_sample_count=clean_count,
            shard_count=len(source_shard_ids),
            weighted_clean_total=weighted_total,
            constant_columns=constant_columns,
            reasons=tuple(reasons),
            gate=self.gate.to_dict(),
        )

    def build_clean_calibration(
        self,
        recipe_ver: str,
        shards: Sequence[ShardCommitRow],
        calibration_revision: int = 0,
        materialize_vectors: bool = True,
    ) -> CalibrationBundle:
        """Pool committed shards, guard them, and fit the clean line profile.

        The profile is fit only on guard-passing active slots: hard fly points
        and masked cavity pads never move the line baseline.  The estimator is
        the same scale-safe pivot moments used by every other path, so a
        post-retraction rebuild is numerically identical to a clean whole-batch
        alignment.

        When ``materialize_vectors`` is false only the governance state is built
        (used by the after-commit refresh); the retraction rebuild asks for the
        scaled vectors so it can reduce and step the canonical clean model.
        """

        source_ids = tuple(shard.shard_id for shard in sorted(shards, key=lambda s: (s.created_at, s.shard_id)))
        slots = tuple(self.collect_shard_slots(shards))

        if not slots:
            profile = self.standard.fit_profile([], recipe_ver)
            readiness = self.evaluate_readiness((), (), source_ids, profile)
            state = LineCalibrationState(
                recipe_ver, int(calibration_revision), readiness.status, False,
                profile, readiness, source_ids, hash_evidence(recipe_ver, source_ids, (), profile.to_dict()),
            )
            return CalibrationBundle(state, (), (), (), ())

        preliminary = self.standard.fit_profile(slots, recipe_ver)
        preliminary_vectors = self.standard.transform_slots(slots, preliminary)
        preliminary_verdicts, _ = self.guard.evaluate_shard("LINE-CALIBRATION", preliminary_vectors)

        clean_slots = tuple(
            slot
            for slot, verdict in zip(slots, preliminary_verdicts)
            if self._is_clean(slot, verdict)
        )

        if clean_slots:
            profile = self.standard.fit_profile(clean_slots, recipe_ver)
        else:
            # Everything is masked/isolated: keep the safe preliminary axis and
            # let the gate report no usable clean evidence.
            profile = preliminary

        # Guard verdicts depend only on raw features/config envelopes, not on
        # the scaling profile, so the preliminary pass already gives the stable
        # per-slot decisions used by the gate and evidence fingerprint.
        readiness = self.evaluate_readiness(slots, preliminary_verdicts, source_ids, profile)
        clean_uids = tuple(
            slot.row.sample_uid
            for slot, verdict in zip(slots, preliminary_verdicts)
            if self._is_clean(slot, verdict)
        )
        evidence_hash = hash_evidence(recipe_ver, source_ids, clean_uids, profile.to_dict())
        state = LineCalibrationState(
            recipe_ver,
            int(calibration_revision),
            readiness.status,
            readiness.ready,
            profile,
            readiness,
            source_ids,
            evidence_hash,
        )

        if not materialize_vectors:
            return CalibrationBundle(state, slots, (), tuple(preliminary_verdicts), clean_slots)

        vectors = tuple(self.standard.transform_slots(slots, profile))
        verdicts_tuple = tuple(self.guard.evaluate_shard("LINE-CALIBRATION", list(vectors))[0])
        return CalibrationBundle(state, slots, vectors, verdicts_tuple, clean_slots)
