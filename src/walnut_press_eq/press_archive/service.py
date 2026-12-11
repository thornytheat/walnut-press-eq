from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

from ..auger_reduce.contracts import ReducedPressSummary, ShardMomentPack
from ..cake_gradient.contracts import PressRidgeModel
from ..oil_standard.contracts import NutScalerProfile
from .contracts import (
    ArchiveConflictError,
    ArchiveSnapshot,
    BatchCheckpoint,
    CommitReceipt,
    RecipeVersionRow,
    RetractionOutcome,
    ShardCommitRow,
)

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS press_recipe_versions (
    recipe_ver TEXT PRIMARY KEY, ridge_lambda REAL NOT NULL, learning_rate REAL NOT NULL,
    max_grad_norm REAL NOT NULL, scaler_json TEXT NOT NULL, active INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS batch_checkpoints (
    checkpoint_id TEXT PRIMARY KEY, recipe_ver TEXT NOT NULL, revision_no INTEGER NOT NULL UNIQUE,
    idempotency_key TEXT NOT NULL UNIQUE, payload_hash TEXT NOT NULL, model_json TEXT NOT NULL,
    summary_json TEXT NOT NULL, status TEXT NOT NULL, created_at TEXT NOT NULL,
    FOREIGN KEY (recipe_ver) REFERENCES press_recipe_versions(recipe_ver)
);
CREATE TABLE IF NOT EXISTS shard_commits (
    shard_id TEXT PRIMARY KEY, batch_id TEXT NOT NULL, recipe_ver TEXT NOT NULL,
    checkpoint_id TEXT NOT NULL, idempotency_key TEXT NOT NULL UNIQUE, status TEXT NOT NULL,
    retract_reason TEXT NOT NULL DEFAULT '', pack_json TEXT NOT NULL, records_json TEXT NOT NULL,
    created_at TEXT NOT NULL, FOREIGN KEY (recipe_ver) REFERENCES press_recipe_versions(recipe_ver)
);
"""


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def compute_payload_hash(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


class PressArchiveService:
    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        cur = self._conn.cursor()
        if self._db_path != ":memory:":
            cur.execute("PRAGMA journal_mode=WAL;")
            cur.execute("PRAGMA synchronous=NORMAL;")
        cur.execute("PRAGMA foreign_keys=ON;")
        cur.executescript(SCHEMA_SQL)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def _row_to_recipe(self, row: sqlite3.Row) -> RecipeVersionRow:
        return RecipeVersionRow(
            row["recipe_ver"], float(row["ridge_lambda"]), float(row["learning_rate"]),
            float(row["max_grad_norm"]), json.loads(row["scaler_json"]), bool(row["active"]), row["created_at"],
        )

    def _row_to_checkpoint(self, row: sqlite3.Row) -> BatchCheckpoint:
        return BatchCheckpoint(
            row["checkpoint_id"], row["recipe_ver"], int(row["revision_no"]), row["idempotency_key"],
            row["payload_hash"], json.loads(row["model_json"]), json.loads(row["summary_json"]),
            row["status"], row["created_at"],
        )

    def _row_to_shard(self, row: sqlite3.Row) -> ShardCommitRow:
        return ShardCommitRow(
            row["shard_id"], row["batch_id"], row["recipe_ver"], row["checkpoint_id"],
            row["idempotency_key"], row["status"], row["retract_reason"],
            json.loads(row["pack_json"]), json.loads(row["records_json"]), row["created_at"],
        )

    def register_recipe(
        self,
        recipe_ver: str,
        ridge_lambda: float = 0.08,
        learning_rate: float = 0.045,
        max_grad_norm: float = 4.0,
        scaler_profile: NutScalerProfile | None = None,
        activate: bool = True,
    ) -> RecipeVersionRow:
        scaler_json = json.dumps({} if scaler_profile is None else scaler_profile.to_dict(), sort_keys=True)
        with self._conn:
            if activate:
                self._conn.execute("UPDATE press_recipe_versions SET active = 0")
            self._conn.execute(
                "INSERT INTO press_recipe_versions VALUES (?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(recipe_ver) DO UPDATE SET ridge_lambda=excluded.ridge_lambda, "
                "learning_rate=excluded.learning_rate, max_grad_norm=excluded.max_grad_norm, "
                "scaler_json=CASE WHEN excluded.scaler_json!='{}' THEN excluded.scaler_json "
                "ELSE press_recipe_versions.scaler_json END, active=excluded.active",
                (recipe_ver, float(ridge_lambda), float(learning_rate), float(max_grad_norm), scaler_json, int(activate), _utc_now()),
            )
        return self.get_recipe(recipe_ver)

    def get_recipe(self, recipe_ver: str) -> RecipeVersionRow:
        row = self._conn.execute("SELECT * FROM press_recipe_versions WHERE recipe_ver = ?", (recipe_ver,)).fetchone()
        if row is None:
            raise ArchiveConflictError("recipe_not_found", f"recipe version {recipe_ver} is not registered")
        return self._row_to_recipe(row)

    def get_active_recipe(self) -> RecipeVersionRow | None:
        row = self._conn.execute("SELECT * FROM press_recipe_versions WHERE active = 1 ORDER BY created_at DESC LIMIT 1").fetchone()
        return None if row is None else self._row_to_recipe(row)

    def latest_revision(self) -> int:
        row = self._conn.execute("SELECT COALESCE(MAX(revision_no), 0) AS rev FROM batch_checkpoints").fetchone()
        return int(row["rev"]) if row else 0

    def latest_checkpoint(self, recipe_ver: str | None = None) -> BatchCheckpoint | None:
        if recipe_ver is None:
            row = self._conn.execute("SELECT * FROM batch_checkpoints ORDER BY revision_no DESC LIMIT 1").fetchone()
        else:
            row = self._conn.execute(
                "SELECT * FROM batch_checkpoints WHERE recipe_ver = ? ORDER BY revision_no DESC LIMIT 1", (recipe_ver,)
            ).fetchone()
        return None if row is None else self._row_to_checkpoint(row)

    def commit_shard_checkpoint(
        self,
        batch_id: str,
        shard_id: str,
        recipe_ver: str,
        idempotency_key: str,
        expected_revision: int | None,
        pack: ShardMomentPack,
        model: PressRidgeModel,
        summary: ReducedPressSummary,
        records_payload: Sequence[dict[str, Any]],
    ) -> CommitReceipt:
        self.get_recipe(recipe_ver)
        payload_hash = compute_payload_hash(
            {"batch_id": batch_id, "shard_id": shard_id, "recipe_ver": recipe_ver, "pack": pack.to_dict(), "records": list(records_payload)}
        )
        existing = self._conn.execute("SELECT * FROM batch_checkpoints WHERE idempotency_key = ?", (idempotency_key,)).fetchone()
        if existing is not None:
            if existing["payload_hash"] != payload_hash:
                raise ArchiveConflictError("idempotency_payload_mismatch", f"idempotency_key {idempotency_key} payload conflict")
            shard_row = self._conn.execute("SELECT shard_id FROM shard_commits WHERE idempotency_key = ?", (idempotency_key,)).fetchone()
            return CommitReceipt(
                existing["checkpoint_id"], int(existing["revision_no"]), existing["recipe_ver"],
                shard_row["shard_id"] if shard_row else shard_id, idempotency_key, True, existing["status"],
            )

        current_rev = self.latest_revision()
        if expected_revision is not None and int(expected_revision) != current_rev:
            raise ArchiveConflictError("optimistic_lock_conflict", f"expected revision {expected_revision}, actual {current_rev}")

        dup_shard = self._conn.execute("SELECT status FROM shard_commits WHERE shard_id = ?", (shard_id,)).fetchone()
        if dup_shard is not None:
            raise ArchiveConflictError("shard_already_exists", f"shard {shard_id} exists ({dup_shard['status']})")

        next_rev = current_rev + 1
        checkpoint_id, now = f"CKPT-{next_rev:06d}", _utc_now()
        with self._conn:
            self._conn.execute(
                "INSERT INTO batch_checkpoints VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    checkpoint_id, recipe_ver, next_rev, idempotency_key, payload_hash,
                    json.dumps(model.to_dict(), sort_keys=True), json.dumps(summary.to_dict(), sort_keys=True), "COMMITTED", now,
                ),
            )
            self._conn.execute(
                "INSERT INTO shard_commits VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    shard_id, batch_id, recipe_ver, checkpoint_id, idempotency_key, "COMMITTED", "",
                    json.dumps(pack.to_dict(), sort_keys=True), json.dumps(list(records_payload), sort_keys=True), now,
                ),
            )
        return CommitReceipt(checkpoint_id, next_rev, recipe_ver, shard_id, idempotency_key, False, "COMMITTED")

    def list_shards(self, recipe_ver: str | None = None, status: str | None = None) -> list[ShardCommitRow]:
        clauses, params = [], []
        if recipe_ver is not None:
            clauses.append("recipe_ver = ?")
            params.append(recipe_ver)
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self._conn.execute(f"SELECT * FROM shard_commits {where} ORDER BY created_at ASC, shard_id ASC", params).fetchall()
        return [self._row_to_shard(r) for r in rows]

    def retract_shard(
        self,
        shard_id: str,
        reason: str,
        recompute_fn: Callable[[str, list[ShardCommitRow]], tuple[PressRidgeModel, ReducedPressSummary]],
        expected_revision: int | None = None,
    ) -> RetractionOutcome:
        target = self._conn.execute("SELECT * FROM shard_commits WHERE shard_id = ?", (shard_id,)).fetchone()
        if target is None:
            raise KeyError(f"shard {shard_id} not found")
        if target["status"] == "RETRACTED":
            raise ArchiveConflictError("shard_already_retracted", f"shard {shard_id} already retracted")

        current_rev = self.latest_revision()
        if expected_revision is not None and int(expected_revision) != current_rev:
            raise ArchiveConflictError("optimistic_lock_conflict", f"expected revision {expected_revision}, actual {current_rev}")

        recipe_ver = target["recipe_ver"]
        remaining = [r for r in self.list_shards(recipe_ver=recipe_ver, status="COMMITTED") if r.shard_id != shard_id]
        rebuilt_model, rebuilt_summary = recompute_fn(recipe_ver, remaining)

        next_rev = current_rev + 1
        checkpoint_id = f"CKPT-{next_rev:06d}"
        idem_key = f"retract:{shard_id}:rev:{next_rev}"
        payload_hash = compute_payload_hash({"action": "retract", "shard_id": shard_id, "reason": reason, "remaining": [r.shard_id for r in remaining]})
        with self._conn:
            self._conn.execute("UPDATE shard_commits SET status='RETRACTED', retract_reason=? WHERE shard_id=?", (reason, shard_id))
            self._conn.execute(
                "INSERT INTO batch_checkpoints VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    checkpoint_id, recipe_ver, next_rev, idem_key, payload_hash,
                    json.dumps(rebuilt_model.to_dict(), sort_keys=True),
                    json.dumps(rebuilt_summary.to_dict(), sort_keys=True), "ROLLED_BACK", _utc_now(),
                ),
            )
        return RetractionOutcome(shard_id, current_rev, next_rev, len(remaining), recipe_ver, reason, checkpoint_id)

    def snapshot(self) -> ArchiveSnapshot:
        active = self.get_active_recipe()
        return ArchiveSnapshot(
            active.recipe_ver if active else "",
            self.latest_revision(),
            tuple(self.list_shards(status="COMMITTED")),
            tuple(self.list_shards(status="RETRACTED")),
            self.latest_checkpoint(),
        )
