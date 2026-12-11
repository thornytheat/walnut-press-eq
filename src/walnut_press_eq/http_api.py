from __future__ import annotations

import json
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from .pipeline import WalnutPressOrchestrator
from .press_archive.contracts import ArchiveConflictError

REGISTERED_ROUTES: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Service health and active press recipe"},
    {"method": "GET", "path": "/routes", "summary": "Registered HTTP endpoint inventory"},
    {"method": "POST", "path": "/oilpress/batches/align", "summary": "Align press batch, reduce shards, step model"},
    {"method": "GET", "path": "/oilpress/archive", "summary": "Inspect active recipe, checkpoint, and shard ledger"},
    {"method": "GET", "path": "/oilpress/calibration", "summary": "Inspect line calibration gate and governed profile"},
    {"method": "POST", "path": "/oilpress/shards/retract", "summary": "Retract faulty expeller shard and roll back (idempotent retry)"},
    {"method": "POST", "path": "/oilpress/rules", "summary": "Register and activate press recipe version"},
)


class WalnutPressHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True

    def __init__(self, server_address: tuple[str, int], orchestrator: WalnutPressOrchestrator, quiet: bool = True) -> None:
        self.orchestrator = orchestrator
        self.state_lock = threading.Lock()
        self.quiet = quiet
        super().__init__(server_address, WalnutPressRequestHandler)


class WalnutPressRequestHandler(BaseHTTPRequestHandler):
    server: WalnutPressHTTPServer

    def log_message(self, format: str, *args: Any) -> None:
        if not self.server.quiet:
            super().log_message(format, *args)

    def _send_json(self, status: int, body: dict[str, Any]) -> None:
        encoded = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def _read_json_body(self) -> dict[str, Any]:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError as exc:
            raise ValueError("invalid Content-Length header") from exc
        if length <= 0 or length > 4 * 1024 * 1024:
            raise ValueError("request body length must be within (0, 4 MiB]")
        try:
            parsed = json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"malformed JSON payload: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ValueError("JSON body must be an object")
        return parsed

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/healthz":
            with self.server.state_lock:
                snap = self.server.orchestrator.archive_state()
            self._send_json(
                HTTPStatus.OK,
                {"status": "ok", "service": "walnut_press_eq", "active_recipe": snap["active_recipe"], "latest_revision": snap["latest_revision"]},
            )
            return
        if path == "/routes":
            self._send_json(HTTPStatus.OK, {"service": "walnut_press_eq", "routes": list(REGISTERED_ROUTES)})
            return
        if path == "/oilpress/archive":
            with self.server.state_lock:
                snap = self.server.orchestrator.archive_state()
            self._send_json(HTTPStatus.OK, snap)
            return
        if path == "/oilpress/calibration":
            query = urlparse(self.path).query
            recipe_ver = None
            for pair in query.split("&"):
                if pair.startswith("recipe_ver="):
                    from urllib.parse import unquote

                    recipe_ver = unquote(pair.split("=", 1)[1]).strip() or None
            with self.server.state_lock:
                body = self.server.orchestrator.calibration_state(recipe_ver)
            self._send_json(HTTPStatus.OK, body)
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found", "message": f"unknown route: GET {path}"})

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        try:
            payload = self._read_json_body()
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "bad_request", "message": str(exc)})
            return

        try:
            if path == "/oilpress/batches/align":
                with self.server.state_lock:
                    result = self.server.orchestrator.align_batch(payload)
                self._send_json(HTTPStatus.OK, result)
                return
            if path == "/oilpress/shards/retract":
                shard_id = str(payload.get("shard_id", "")).strip()
                if not shard_id:
                    raise ValueError("shard_id is required")
                expected_rev = None if payload.get("expected_revision") is None else int(payload["expected_revision"])
                retract_idem = payload.get("idempotency_key") or payload.get("retract_idempotency_key")
                idempotency_key = str(retract_idem).strip() if retract_idem else None
                replay = bool(payload.get("replay", payload.get("idempotent_retry", False)))
                with self.server.state_lock:
                    result = self.server.orchestrator.retract_shard(
                        shard_id,
                        str(payload.get("reason", "manual_retraction")),
                        expected_rev,
                        idempotency_key=idempotency_key,
                        replay=replay,
                    )
                self._send_json(HTTPStatus.OK, result)
                return
            if path == "/oilpress/rules":
                recipe_ver = str(payload.get("recipe_ver", "")).strip()
                if not recipe_ver:
                    raise ValueError("recipe_ver is required")
                with self.server.state_lock:
                    result = self.server.orchestrator.register_recipe(
                        recipe_ver, float(payload.get("ridge_lambda", 0.08)),
                        float(payload.get("learning_rate", 0.045)), float(payload.get("max_grad_norm", 4.0)),
                        bool(payload.get("activate", True)),
                    )
                self._send_json(HTTPStatus.OK, result)
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found", "message": f"unknown route: POST {path}"})
        except ArchiveConflictError as exc:
            self._send_json(HTTPStatus.CONFLICT, {"error": exc.code, "message": exc.message})
        except KeyError as exc:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found", "message": str(exc)})
        except (ValueError, TypeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "bad_request", "message": str(exc)})


def create_server(
    host: str = "127.0.0.1", port: int = 8080, db_path: str | Path = ":memory:", quiet: bool = True
) -> WalnutPressHTTPServer:
    return WalnutPressHTTPServer((host, int(port)), orchestrator=WalnutPressOrchestrator(db_path=db_path), quiet=quiet)
