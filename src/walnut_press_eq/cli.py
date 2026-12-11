from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from .http_api import create_server
from .pipeline import WalnutPressOrchestrator


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="walnut_press_eq",
        description="Walnut kernel screw-press cake residual oil micro-batch alignment CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo_p = sub.add_parser("demo", help="Run multi-expeller press alignment and five-state parity demo")
    demo_p.add_argument("--db", default=":memory:", help="SQLite archive path")

    bench_p = sub.add_parser("bench", help="Run O(N) throughput, P95 latency, and tracemalloc benchmark")
    bench_p.add_argument("--runs", type=int, default=600, help="Number of reduction cycles")
    bench_p.add_argument("--pack-size", type=int, default=32, help="Records per pack")

    replay_p = sub.add_parser("fault-replay", help="Replay fault isolation, idempotency, rollback, and recipe switch")
    replay_p.add_argument("--db", default=":memory:", help="SQLite archive path")

    serve_p = sub.add_parser("serve", help="Start stdlib HTTP API server")
    serve_p.add_argument("--host", default="127.0.0.1", help="Bind host address")
    serve_p.add_argument("--port", type=int, default=8080, help="Listen port")
    serve_p.add_argument("--db", default=":memory:", help="SQLite archive path")
    serve_p.add_argument("--verbose", action="store_true", help="Enable HTTP request logs")

    return parser


def _emit_json(data: dict) -> None:
    sys.stdout.write(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def run_cli(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        orch = WalnutPressOrchestrator(db_path=args.db)
        try:
            payload = orch.run_demo()
            summary = {
                "command": "demo",
                "receipt": payload["receipt"],
                "intake": payload["intake"],
                "guard_decision": payload["guard_decision"],
                "calibration": payload["calibration"],
                "calibration_ready": payload["calibration_ready"],
                "calibration_status": payload["calibration_status"],
                "target_mean_oil_pct": round(payload["summary"]["target_mean"], 6),
                "target_var_oil_pct": round(payload["summary"]["target_variance"], 6),
                "residual_audit": payload["residual_audit"],
                "five_state_parity": {
                    "passed": payload["parity"]["passed"],
                    "max_mean_diff": payload["parity"]["max_mean_diff"],
                    "max_var_diff": payload["parity"]["max_var_diff"],
                    "max_weight_diff": payload["parity"]["max_weight_diff"],
                    "max_bias_diff": payload["parity"]["max_bias_diff"],
                },
            }
            _emit_json(summary)
        finally:
            orch.close()
        return 0

    if args.command == "bench":
        orch = WalnutPressOrchestrator(db_path=":memory:")
        try:
            metrics = orch.run_benchmark(runs=args.runs, pack_size=args.pack_size)
            _emit_json({"command": "bench", **metrics})
        finally:
            orch.close()
        return 0

    if args.command == "fault-replay":
        orch = WalnutPressOrchestrator(db_path=args.db)
        try:
            replay_out = orch.run_fault_replay()
            _emit_json({"command": "fault-replay", **replay_out})
        finally:
            orch.close()
        return 0

    if args.command == "serve":
        server = create_server(
            host=args.host,
            port=args.port,
            db_path=args.db,
            quiet=not args.verbose,
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            server.orchestrator.close()
        return 0

    parser.error(f"unsupported command: {args.command}")
    return 2


def main() -> int:
    return run_cli()
