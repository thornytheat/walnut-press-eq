from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from dataclasses import asdict, dataclass, replace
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
    created_at TEXT NOT NULL, window_json TEXT NOT NULL DEFAULT '',
    FOREIGN KEY (recipe_ver) REFERENCES press_recipe_versions(recipe_ver)
);
CREATE TABLE IF NOT EXISTS retraction_receipts (
    shard_id TEXT PRIMARY KEY,
    recipe_ver TEXT NOT NULL,
    idempotency_key TEXT NOT NULL DEFAULT '',
    reason TEXT NOT NULL DEFAULT '',
    request_hash TEXT NOT NULL DEFAULT '',
    outcome_json TEXT NOT NULL,
    checkpoint_id TEXT NOT NULL,
    new_revision INTEGER NOT NULL,
    previous_revision INTEGER NOT NULL,
    remaining_shards INTEGER NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS calibration_states (
    recipe_ver TEXT PRIMARY KEY,
    calibration_revision INTEGER NOT NULL,
    status TEXT NOT NULL,
    ready INTEGER NOT NULL,
    evidence_hash TEXT NOT NULL DEFAULT '',
    state_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""

MIGRATION_SQL = (
    "ALTER TABLE shard_commits ADD COLUMN window_json TEXT NOT NULL DEFAULT ''"
)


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
        # timeout installs a busy_timeout so concurrent retries/processes wait
        # for the short write transaction instead of failing immediately.
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False, timeout=15.0)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        cur = self._conn.cursor()
        if self._db_path != ":memory:":
            cur.execute("PRAGMA journal_mode=WAL;")
            cur.execute("PRAGMA synchronous=NORMAL;")
            cur.execute("PRAGMA busy_timeout=15000;")
        cur.execute("PRAGMA foreign_keys=ON;")
        cur.executescript(SCHEMA_SQL)
        self._migrate_schema(cur)
        self._conn.commit()

    def _migrate_schema(self, cur: sqlite3.Cursor) -> None:
        columns = {row["name"] for row in cur.execute("PRAGMA table_info(shard_commits)").fetchall()}
        if "window_json" not in columns:
            try:
                cur.execute(MIGRATION_SQL)
            except sqlite3.OperationalError:
                # Another connection/process may have applied the migration first.
                pass

    def close(self) -> None:
        with self._lock:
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
        window_raw = row["window_json"] if "window_json" in row.keys() else ""
        window_payload = json.loads(window_raw) if window_raw else None
        return ShardCommitRow(
            row["shard_id"], row["batch_id"], row["recipe_ver"], row["checkpoint_id"],
            row["idempotency_key"], row["status"], row["retract_reason"],
            json.loads(row["pack_json"]), json.loads(row["records_json"]), row["created_at"],
            window_payload,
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
        window: Any | None = None,
    ) -> CommitReceipt:
        with self._lock:
            return self._commit_shard_checkpoint_locked(
                batch_id, shard_id, recipe_ver, idempotency_key, expected_revision,
                pack, model, summary, records_payload, window,
            )

    def _commit_shard_checkpoint_locked(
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
        window: Any | None,
    ) -> CommitReceipt:
        self.get_recipe(recipe_ver)
        window_payload = self._window_to_dict(window)
        window_json = json.dumps(window_payload, sort_keys=True) if window_payload else ""
        payload_hash = compute_payload_hash(
            {
                "batch_id": batch_id,
                "shard_id": shard_id,
                "recipe_ver": recipe_ver,
                "pack": pack.to_dict(),
                "records": list(records_payload),
                "window": window_payload,
            }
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
                "INSERT INTO shard_commits (shard_id, batch_id, recipe_ver, checkpoint_id, idempotency_key, "
                "status, retract_reason, pack_json, records_json, created_at, window_json) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    shard_id, batch_id, recipe_ver, checkpoint_id, idempotency_key, "COMMITTED", "",
                    json.dumps(pack.to_dict(), sort_keys=True), json.dumps(list(records_payload), sort_keys=True), now, window_json,
                ),
            )
        return CommitReceipt(checkpoint_id, next_rev, recipe_ver, shard_id, idempotency_key, False, "COMMITTED")

    @staticmethod
    def _window_to_dict(window: Any | None) -> dict[str, int] | None:
        if window is None:
            return None
        if hasattr(window, "to_dict"):
            data = window.to_dict()
            return {"start_ms": int(data["start_ms"]), "end_ms": int(data["end_ms"])}
        if isinstance(window, dict) and window:
            return {"start_ms": int(window["start_ms"]), "end_ms": int(window["end_ms"])}
        return None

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

    def _receipt_to_outcome(self, row: sqlite3.Row) -> RetractionOutcome:
        payload = json.loads(row["outcome_json"])
        return RetractionOutcome(
            shard_id=str(payload["shard_id"]),
            previous_revision=int(payload["previous_revision"]),
            new_revision=int(payload["new_revision"]),
            remaining_shards=int(payload["remaining_shards"]),
            recipe_ver=str(payload["recipe_ver"]),
            reason=str(payload.get("reason", row["reason"])),
            checkpoint_id=str(payload["checkpoint_id"]),
            replayed=bool(payload.get("replayed", False)),
        )

    @staticmethod
    def _duplicate_is_retry(
        receipt_row: sqlite3.Row, reason: str, idempotency_key: str | None, replay_duplicate: bool
    ) -> bool:
        if replay_duplicate:
            return True
        stored_key = receipt_row["idempotency_key"] or ""
        if idempotency_key and stored_key and idempotency_key == stored_key:
            return True
        # A retry resends the same withdrawal request (same reason); a second
        # *different* retraction instruction against an already retracted
        # shard keeps the historical conflict contract.
        if reason and reason == receipt_row["reason"]:
            return True
        return False

    def retract_shard(
        self,
        shard_id: str,
        reason: str,
        recompute_fn: Callable[[str, list[ShardCommitRow]], tuple[PressRidgeModel, ReducedPressSummary]],
        expected_revision: int | None = None,
        idempotency_key: str | None = None,
        replay_duplicate: bool = False,
    ) -> RetractionOutcome:
        """Retract a shard exactly once.

        A persisted ``retraction_receipts`` row makes retraction idempotent
        across restarts and concurrent retries: duplicate calls receive the
        original :class:`RetractionOutcome` (``replayed=True``) and never create
        a second rollback checkpoint.  Concurrent first-time retries are
        serialized by the process lock and a ``BEGIN IMMEDIATE`` write
        transaction plus the receipt primary key.
        """

        with self._lock:
            target = self._conn.execute("SELECT * FROM shard_commits WHERE shard_id = ?", (shard_id,)).fetchone()
            if target is None:
                raise KeyError(f"shard {shard_id} not found")

            receipt_row = self._conn.execute(
                "SELECT * FROM retraction_receipts WHERE shard_id = ?", (shard_id,)
            ).fetchone()
            if receipt_row is not None:
                outcome = self._receipt_to_outcome(receipt_row)
                if self._duplicate_is_retry(receipt_row, reason, idempotency_key, replay_duplicate):
                    return replace(outcome, replayed=True)
                raise ArchiveConflictError(
                    "shard_already_retracted", f"shard {shard_id} already retracted"
                )

            current_rev = self.latest_revision()
            if expected_revision is not None and int(expected_revision) != current_rev:
                raise ArchiveConflictError(
                    "optimistic_lock_conflict",
                    f"expected revision {expected_revision}, actual {current_rev}",
                )

            recipe_ver = target["recipe_ver"]
            remaining = [
                r for r in self.list_shards(recipe_ver=recipe_ver, status="COMMITTED")
                if r.shard_id != shard_id
            ]
            # Heavy deterministic rebuild happens before taking the write lock;
            # the callback must be read-only with respect to this archive.
            rebuilt_model, rebuilt_summary = recompute_fn(recipe_ver, remaining)

            request_hash = compute_payload_hash(
                {
                    "action": "retract",
                    "shard_id": shard_id,
                    "reason": reason,
                    "idempotency_key": idempotency_key or "",
                    "expected_revision": expected_revision,
                    "remaining": [r.shard_id for r in remaining],
                }
            )
            try:
                self._conn.execute("BEGIN IMMEDIATE")
            except sqlite3.OperationalError:
                # Another process holds the write lock; busy_timeout already
                # waited.  Continue and let the guarded writes decide.
                pass

            try:
                raced_receipt = self._conn.execute(
                    "SELECT * FROM retraction_receipts WHERE shard_id = ?", (shard_id,)
                ).fetchone()
                if raced_receipt is not None:
                    self._conn.commit()
                    return replace(self._receipt_to_outcome(raced_receipt), replayed=True)

                raced_target = self._conn.execute(
                    "SELECT status FROM shard_commits WHERE shard_id = ?", (shard_id,)
                ).fetchone()
                if raced_target is not None and raced_target["status"] == "RETRACTED":
                    raced_receipt = self._conn.execute(
                        "SELECT * FROM retraction_receipts WHERE shard_id = ?", (shard_id,)
                    ).fetchone()
                    self._conn.commit()
                    if raced_receipt is not None:
                        return replace(self._receipt_to_outcome(raced_receipt), replayed=True)

                locked_rev = self.latest_revision()
                if expected_revision is not None and int(expected_revision) != locked_rev:
                    self._conn.rollback()
                    raise ArchiveConflictError(
                        "optimistic_lock_conflict",
                        f"expected revision {expected_revision}, actual {locked_rev}",
                    )

                next_rev = locked_rev + 1
                checkpoint_id = f"CKPT-{next_rev:06d}"
                idem_key = f"retract:{shard_id}:rev:{next_rev}"
                payload_hash = compute_payload_hash(
                    {"action": "retract", "shard_id": shard_id, "reason": reason,
                     "remaining": [r.shard_id for r in remaining]}
                )
                now = _utc_now()
                outcome = RetractionOutcome(
                    shard_id, current_rev, next_rev, len(remaining), recipe_ver, reason, checkpoint_id, False
                )
                self._conn.execute(
                    "UPDATE shard_commits SET status='RETRACTED', retract_reason=? WHERE shard_id=?",
                    (reason, shard_id),
                )
                self._conn.execute(
                    "INSERT INTO batch_checkpoints VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        checkpoint_id, recipe_ver, next_rev, idem_key, payload_hash,
                        json.dumps(rebuilt_model.to_dict(), sort_keys=True),
                        json.dumps(rebuilt_summary.to_dict(), sort_keys=True),
                        "ROLLED_BACK", now,
                    ),
                )
                self._conn.execute(
                    "INSERT INTO retraction_receipts "
                    "(shard_id, recipe_ver, idempotency_key, reason, request_hash, outcome_json, "
                    "checkpoint_id, new_revision, previous_revision, remaining_shards, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        shard_id, recipe_ver, idempotency_key or "", reason, request_hash,
                        json.dumps(outcome.to_dict(), sort_keys=True), checkpoint_id,
                        next_rev, current_rev, len(remaining), now,
                    ),
                )
                self._conn.commit()
                return outcome
            except sqlite3.IntegrityError:
                self._conn.rollback()
                receipt_row = self._conn.execute(
                    "SELECT * FROM retraction_receipts WHERE shard_id = ?", (shard_id,)
                ).fetchone()
                if receipt_row is not None:
                    return replace(self._receipt_to_outcome(receipt_row), replayed=True)
                raise
            except Exception:
                if self._conn.in_transaction:
                    self._conn.rollback()
                raise

    def get_retraction_receipt(self, shard_id: str) -> RetractionOutcome | None:
        row = self._conn.execute(
            "SELECT * FROM retraction_receipts WHERE shard_id = ?", (shard_id,)
        ).fetchone()
        return None if row is None else self._receipt_to_outcome(row)

    def upsert_calibration_state(self, state_payload: dict[str, Any]) -> None:
        recipe_ver = str(state_payload["recipe_ver"])
        now = _utc_now()
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO calibration_states "
                "(recipe_ver, calibration_revision, status, ready, evidence_hash, state_json, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(recipe_ver) DO UPDATE SET calibration_revision=excluded.calibration_revision, "
                "status=excluded.status, ready=excluded.ready, evidence_hash=excluded.evidence_hash, "
                "state_json=excluded.state_json, updated_at=excluded.updated_at",
                (
                    recipe_ver,
                    int(state_payload.get("calibration_revision", state_payload.get("revision", 0))),
                    str(state_payload.get("status", "provisional")),
                    1 if bool(state_payload.get("ready", state_payload.get("enabled", False))) else 0,
                    str(state_payload.get("evidence_hash", "")),
                    json.dumps(state_payload, sort_keys=True, ensure_ascii=False),
                    now,
                ),
            )

    def get_calibration_state(self, recipe_ver: str) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT * FROM calibration_states WHERE recipe_ver = ?", (recipe_ver,)
        ).fetchone()
        if row is None:
            return None
        return {
            "recipe_ver": row["recipe_ver"],
            "calibration_revision": int(row["calibration_revision"]),
            "status": row["status"],
            "ready": bool(row["ready"]),
            "evidence_hash": row["evidence_hash"],
            "state": json.loads(row["state_json"]),
            "updated_at": row["updated_at"],
        }

    def list_calibration_states(self) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM calibration_states ORDER BY updated_at ASC, recipe_ver ASC"
        ).fetchall()
        return [
            {
                "recipe_ver": row["recipe_ver"],
                "calibration_revision": int(row["calibration_revision"]),
                "status": row["status"],
                "ready": bool(row["ready"]),
                "evidence_hash": row["evidence_hash"],
                "state": json.loads(row["state_json"]),
                "updated_at": row["updated_at"],
            }
            for row in rows
        ]

    def snapshot(self) -> ArchiveSnapshot:
        active = self.get_active_recipe()
        return ArchiveSnapshot(
            active.recipe_ver if active else "",
            self.latest_revision(),
            tuple(self.list_shards(status="COMMITTED")),
            tuple(self.list_shards(status="RETRACTED")),
            self.latest_checkpoint(),
            tuple(self.list_calibration_states()),
        )
