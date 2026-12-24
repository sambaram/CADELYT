"""Thin stdlib JSON bridge around a live SupportDeskEnv instance."""

from __future__ import annotations

import argparse
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from supportdesk.engine import SupportDeskEnv
from supportdesk.scenarios import DEFAULT_SEED, generate_tasks, list_task_ids
from supportdesk.schema import ALLOWED_TOOLS, COMPANY_POLICIES, Action

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000
MAX_BODY_BYTES = 64_000


class EnvBridge:
    def __init__(self, seed: int = DEFAULT_SEED) -> None:
        self.seed = int(seed)
        self.env = SupportDeskEnv(seed=self.seed, max_steps=8)
        self.lock = threading.Lock()
        self.env.reset("task_00")

    def close(self) -> None:
        with self.lock:
            self.env.close()


def _json_bytes(payload: dict[str, Any] | list[Any], status: int = 200) -> tuple[int, bytes]:
    return status, json.dumps(payload, default=str).encode("utf-8")


def tasks_payload(seed: int) -> dict[str, Any]:
    tasks = [
        {
            "task_id": task.task_id,
            "scenario": task.scenario,
            "difficulty": task.difficulty,
            "max_steps": task.max_steps,
        }
        for task in generate_tasks(seed, difficulty="all")
    ]
    return {"ok": True, "tasks": tasks}


def reset_payload(env: SupportDeskEnv) -> dict[str, Any]:
    observation = None if env._last_observation is None else env._last_observation.to_dict()
    return {
        "ok": True,
        "observation": observation,
        "policies": COMPANY_POLICIES,
        "reset_ms": env.reset_ms,
        "step_count": env.step_count,
        "max_steps": env.max_steps,
        "task_id": None if env.task is None else env.task.task_id,
        "ticket_id": None if env.task is None else env.task.ticket_id,
        "customer_id": None if env.task is None else env.task.customer_id,
    }


def step_payload(env: SupportDeskEnv, reward: float, done: bool) -> dict[str, Any]:
    observation = None if env._last_observation is None else env._last_observation.to_dict()
    payload = {
        "ok": True,
        "observation": observation,
        "reward": reward,
        "done": done,
        "traces": [trace.to_dict() for trace in env.traces],
        "eval_result": None,
        "step_count": env.step_count,
        "max_steps": env.max_steps,
        "verify_ms": env.verify_ms,
        "violation": env.violation,
    }
    if done:
        payload["eval_result"] = None if env.eval_result is None else env.eval_result.to_dict()
    return payload


def make_handler(bridge: EnvBridge) -> type[BaseHTTPRequestHandler]:
    class ApiHandler(BaseHTTPRequestHandler):
        server_version = "SupportDeskAPI/1.0"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _cors(self) -> None:
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")

        def _send(self, status: int, body: bytes, content_type: str = "application/json; charset=utf-8") -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self._cors()
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length") or 0)
            if length > MAX_BODY_BYTES:
                raise ValueError("request body too large")
            raw = self.rfile.read(length) if length else b"{}"
            if not raw:
                return {}
            payload = json.loads(raw.decode("utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("JSON body must be an object")
            return payload

        def do_OPTIONS(self) -> None:  # noqa: N802
            self.send_response(204)
            self._cors()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            if path in {"/", "/api/health"}:
                status, body = _json_bytes(
                    {
                        "ok": True,
                        "service": "supportdesk-api",
                        "docs": ["/api/tasks", "/api/reset", "/api/step"],
                    }
                )
                self._send(status, body)
                return
            if path == "/api/tasks":
                status, body = _json_bytes(tasks_payload(bridge.seed))
                self._send(status, body)
                return
            status, body = _json_bytes({"ok": False, "error": "not_found"}, 404)
            self._send(status, body)

        def do_POST(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            try:
                payload = self._read_json()
            except (ValueError, json.JSONDecodeError) as exc:
                status, body = _json_bytes(
                    {"ok": False, "error": "invalid_json", "detail": str(exc)},
                    400,
                )
                self._send(status, body)
                return

            if path == "/api/reset":
                task_id = str(payload.get("task_id") or "task_00")
                allowed = set(list_task_ids(bridge.seed, difficulty="all"))
                if task_id not in allowed:
                    status, body = _json_bytes(
                        {"ok": False, "error": "unknown_task", "task_id": task_id},
                        400,
                    )
                    self._send(status, body)
                    return
                with bridge.lock:
                    bridge.env.reset(task_id)
                    status, body = _json_bytes(reset_payload(bridge.env))
                self._send(status, body)
                return

            if path == "/api/step":
                tool = str(payload.get("tool") or "")
                args = payload.get("args") or {}
                if tool not in ALLOWED_TOOLS:
                    status, body = _json_bytes({"ok": False, "error": "unknown_tool", "tool": tool}, 400)
                    self._send(status, body)
                    return
                if not isinstance(args, dict):
                    status, body = _json_bytes({"ok": False, "error": "invalid_args"}, 400)
                    self._send(status, body)
                    return
                with bridge.lock:
                    if bridge.env.task is None:
                        bridge.env.reset("task_00")
                    result = bridge.env.step(Action(tool=tool, args=args))
                    done = bool(result.terminated or result.truncated)
                    status, body = _json_bytes(step_payload(bridge.env, result.reward, done))
                self._send(status, body)
                return

            status, body = _json_bytes({"ok": False, "error": "not_found"}, 404)
            self._send(status, body)

    return ApiHandler


def make_server(
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    seed: int = DEFAULT_SEED,
) -> ThreadingHTTPServer:
    bridge = EnvBridge(seed=seed)
    server = ThreadingHTTPServer((host, int(port)), make_handler(bridge))
    server.bridge = bridge  # type: ignore[attr-defined]
    return server


def serve(host: str = DEFAULT_HOST, port: int = DEFAULT_PORT) -> None:
    server = make_server(host, port)
    print(f"SupportDesk API running at http://localhost:{server.server_address[1]}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down API.", flush=True)
    finally:
        server.bridge.close()  # type: ignore[attr-defined]
        server.server_close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the SupportDeskEnv JSON API.")
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = parser.parse_args(argv)
    serve(args.host, args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
