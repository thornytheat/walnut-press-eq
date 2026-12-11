from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


class ArchiveConflictError(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class RecipeVersionRow:
    recipe_ver: str
    ridge_lambda: float
    learning_rate: float
    max_grad_norm: float
    scaler_payload: dict[str, Any]
    active: bool
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BatchCheckpoint:
    checkpoint_id: str
    recipe_ver: str
    revision_no: int
    idempotency_key: str
    payload_hash: str
    model_payload: dict[str, Any]
    summary_payload: dict[str, Any]
    status: str
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ShardCommitRow:
    shard_id: str
    batch_id: str
    recipe_ver: str
    checkpoint_id: str
    idempotency_key: str
    status: str
    retract_reason: str
    pack_payload: dict[str, Any]
    records_payload: list[dict[str, Any]]
    created_at: str
    window_payload: dict[str, int] | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["record_count"] = len(self.records_payload)
        del data["records_payload"]
        return data


@dataclass(frozen=True)
class CommitReceipt:
    checkpoint_id: str
    revision_no: int
    recipe_ver: str
    shard_id: str
    idempotency_key: str
    replayed: bool
    status: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RetractionOutcome:
    shard_id: str
    previous_revision: int
    new_revision: int
    remaining_shards: int
    recipe_ver: str
    reason: str
    checkpoint_id: str
    replayed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ArchiveSnapshot:
    active_recipe: str
    latest_revision: int
    committed_shards: tuple[ShardCommitRow, ...]
    retracted_shards: tuple[ShardCommitRow, ...]
    latest_checkpoint: BatchCheckpoint | None
    calibrations: tuple[dict[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "active_recipe": self.active_recipe,
            "latest_revision": self.latest_revision,
            "committed_shards": [row.to_dict() for row in self.committed_shards],
            "retracted_shards": [row.to_dict() for row in self.retracted_shards],
            "latest_checkpoint": None if self.latest_checkpoint is None else self.latest_checkpoint.to_dict(),
            "calibrations": [dict(item) for item in self.calibrations],
        }
