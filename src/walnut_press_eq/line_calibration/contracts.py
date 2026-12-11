"""Line-wide calibration governance contracts.

The "line calibration" (全线标定) is the versioned feature scaling baseline that
is only allowed to govern the whole production line once enough *clean* evidence
has accumulated across multiple expellers and the calibrated columns actually
vary.  A single machine, a constant setting (e.g. a fixed cake gap) or a batch
contaminated by isolated fly points must never be promoted to the line baseline.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

from ..kernel_intake.contracts import FEATURE_KEYS
from ..oil_standard.contracts import NutScalerProfile

CALIBRATION_STATUS_PROVISIONAL = "provisional"
CALIBRATION_STATUS_LINE_READY = "line_ready"
CALIBRATION_STATUS_EMPTY = "empty"


@dataclass(frozen=True)
class CalibrationGateConfig:
    """Evidence thresholds for enabling the line-wide calibration."""

    min_expellers: int = 2
    min_clean_samples: int = 4
    variance_floor: float = 1e-12
    require_varied_columns: bool = True
    required_columns: tuple[str, ...] = FEATURE_KEYS

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["required_columns"] = list(self.required_columns)
        return data

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None) -> "CalibrationGateConfig":
        if not payload:
            return cls()
        columns = payload.get("required_columns")
        return cls(
            min_expellers=int(payload.get("min_expellers", cls.min_expellers)),
            min_clean_samples=int(payload.get("min_clean_samples", cls.min_clean_samples)),
            variance_floor=float(payload.get("variance_floor", cls.variance_floor)),
            require_varied_columns=bool(payload.get("require_varied_columns", True)),
            required_columns=tuple(str(c) for c in columns) if isinstance(columns, list) and columns else FEATURE_KEYS,
        )


@dataclass(frozen=True)
class CalibrationReadiness:
    ready: bool
    status: str
    expeller_count: int
    clean_sample_count: int
    shard_count: int
    weighted_clean_total: float
    constant_columns: tuple[str, ...]
    reasons: tuple[str, ...]
    gate: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ready": self.ready,
            "status": self.status,
            "enabled": self.ready,
            "expeller_count": self.expeller_count,
            "clean_sample_count": self.clean_sample_count,
            "shard_count": self.shard_count,
            "weighted_clean_total": self.weighted_clean_total,
            "constant_columns": list(self.constant_columns),
            "reasons": list(self.reasons),
            "blockers": list(self.reasons),
            "gate": self.gate,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "CalibrationReadiness":
        return cls(
            ready=bool(payload.get("ready", False)),
            status=str(payload.get("status", CALIBRATION_STATUS_PROVISIONAL)),
            expeller_count=int(payload.get("expeller_count", 0)),
            clean_sample_count=int(payload.get("clean_sample_count", 0)),
            shard_count=int(payload.get("shard_count", 0)),
            weighted_clean_total=float(payload.get("weighted_clean_total", 0.0)),
            constant_columns=tuple(str(c) for c in payload.get("constant_columns", ())),
            reasons=tuple(str(r) for r in payload.get("reasons", ())),
            gate=dict(payload.get("gate", {})),
        )


@dataclass(frozen=True)
class LineCalibrationState:
    """Persisted, deterministic calibration snapshot for one recipe version."""

    recipe_ver: str
    calibration_revision: int
    status: str
    ready: bool
    profile: NutScalerProfile
    readiness: CalibrationReadiness
    source_shard_ids: tuple[str, ...]
    evidence_hash: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "recipe_ver": self.recipe_ver,
            "calibration_revision": self.calibration_revision,
            "revision": self.calibration_revision,
            "status": self.status,
            "ready": self.ready,
            "enabled": self.ready,
            "profile": self.profile.to_dict(),
            "readiness": self.readiness.to_dict(),
            "source_shard_ids": list(self.source_shard_ids),
            "evidence_hash": self.evidence_hash,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "LineCalibrationState":
        return cls(
            recipe_ver=str(payload["recipe_ver"]),
            calibration_revision=int(payload.get("calibration_revision", payload.get("revision", 0))),
            status=str(payload.get("status", CALIBRATION_STATUS_PROVISIONAL)),
            ready=bool(payload.get("ready", payload.get("enabled", False))),
            profile=NutScalerProfile.from_dict(payload["profile"]),
            readiness=CalibrationReadiness.from_dict(payload.get("readiness", {})),
            source_shard_ids=tuple(str(s) for s in payload.get("source_shard_ids", ())),
            evidence_hash=str(payload.get("evidence_hash", "")),
        )


def hash_evidence(recipe_ver: str, source_shard_ids: Sequence[str], clean_uids: Sequence[str], profile_payload: dict[str, Any]) -> str:
    """Deterministic fingerprint of the evidence that produced a calibration."""

    encoded = json.dumps(
        {
            "recipe_ver": recipe_ver,
            "source_shard_ids": sorted(source_shard_ids),
            "clean_uids": sorted(clean_uids),
            "profile": profile_payload,
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()
