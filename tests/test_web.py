"""HTTP smoke tests for the SupportDeskEnv studio."""

from __future__ import annotations

import json
import sys
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from supportdesk.web import make_server


def _request(url: str, payload: dict | None = None) -> tuple[int, dict | str]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if payload is not None else {},
        method="GET" if payload is None else "POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            raw = response.read().decode("utf-8")
            content_type = response.headers.get("Content-Type", "")
            if "application/json" in content_type:
                return response.status, json.loads(raw)
            return response.status, raw
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8")
        try:
            return exc.code, json.loads(raw)
        except json.JSONDecodeError:
            return exc.code, raw


class WebStudioSmokeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.server = make_server("127.0.0.1", 0)
        cls.port = int(cls.server.server_address[1])
        cls.base = f"http://127.0.0.1:{cls.port}"
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.studio.close()
        cls.server.server_close()
        cls.thread.join(timeout=5)

    def test_index_exposes_studio_markup_and_cdns(self) -> None:
        status, html = _request(self.base + "/")
        self.assertEqual(status, 200)
        self.assertIsInstance(html, str)
        for marker in (
            'data-testid="tab-tickets"',
            'data-testid="tab-customers"',
            'data-testid="tab-orders"',
            'data-testid="tab-policies"',
            'data-testid="reply-input"',
            'data-testid="submit-ticket-btn"',
            'data-testid="issue-refund-btn"',
            'data-testid="reset-btn"',
            "https://cdn.tailwindcss.com",
            "https://unpkg.com/lenis",
            "new Lenis({ autoRaf: true })",
            "lucide.createIcons()",
            "Inter",
            "JetBrains Mono",
            "#09090b",
            "#111113",
        ):
            self.assertIn(marker, html)

    def test_web_text_files_do_not_contain_mojibake_markers(self) -> None:
        markers = ("\u00c2", "\u00c3", "\u00e2", "\u00f0", "\ufffd", chr(0x9d))
        web_root = ROOT / "web"
        if not web_root.is_dir():
            self.skipTest("optional local web/ assets are not present")
        for path in web_root.iterdir():
            if path.is_file() and path.suffix.lower() in {".html", ".js", ".css", ".svg"}:
                text = path.read_text(encoding="utf-8")
                for marker in markers:
                    self.assertNotIn(marker, text, f"{path.relative_to(ROOT)} contains mojibake {marker!r}")

    def test_reset_and_tool_steps_drive_the_env(self) -> None:
        status, health = _request(self.base + "/api/health")
        self.assertEqual(status, 200)
        self.assertTrue(health["ok"])

        status, tasks = _request(self.base + "/api/tasks")
        self.assertEqual(status, 200)
        self.assertEqual(len(tasks["tasks"]), 50)
        self.assertEqual(tasks["tasks"][0]["task_id"], "task_00")
        self.assertEqual(tasks["tasks"][-1]["task_id"], "task_49")

        status, policies = _request(self.base + "/api/policies")
        self.assertEqual(status, 200)
        self.assertIn("P1_REFUND_WINDOW", json.dumps(policies))

        status, reset = _request(self.base + "/api/reset", {"task_id": "task_00"})
        self.assertEqual(status, 200)
        self.assertEqual(reset["task_id"], "task_00")
        self.assertGreaterEqual(reset["reset_ms"], 0.0)
        ticket_id = reset["ticket_id"]
        customer_id = reset["customer_id"]

        status, ticket = _request(
            self.base + "/api/step",
            {"tool": "get_ticket", "args": {"ticket_id": ticket_id}},
        )
        self.assertEqual(status, 200)
        self.assertEqual(ticket["last_result"]["ticket_id"], ticket_id)
        self.assertEqual(ticket["step"], 1)

        status, customer = _request(
            self.base + "/api/step",
            {"tool": "get_customer", "args": {"customer_id": customer_id}},
        )
        self.assertEqual(status, 200)
        self.assertIn("name", customer["last_result"])
        self.assertIn("tier", customer["last_result"])

        status, listed = _request(
            self.base + "/api/step",
            {"tool": "list_customer_orders", "args": {"customer_id": customer_id}},
        )
        self.assertEqual(status, 200)
        self.assertTrue(listed["last_result"]["orders"])
        order_id = listed["last_result"]["orders"][0]["order_id"]

        status, order = _request(
            self.base + "/api/step",
            {"tool": "get_order", "args": {"order_id": order_id}},
        )
        self.assertEqual(status, 200)
        for field in (
            "item_name",
            "category",
            "is_final_sale",
            "shipping_note",
            "days_since_delivery",
            "amount",
            "status",
        ):
            self.assertIn(field, order["last_result"])

        status, state = _request(self.base + "/api/state")
        self.assertEqual(status, 200)
        self.assertEqual(len(state["traces"]), 4)
        self.assertEqual(state["traces"][0]["tool"], "get_ticket")

    def test_unknown_tool_is_rejected(self) -> None:
        status, payload = _request(
            self.base + "/api/step",
            {"tool": "drop_table", "args": {}},
        )
        self.assertEqual(status, 400)
        self.assertEqual(payload["error"], "unknown_tool")


if __name__ == "__main__":
    unittest.main(verbosity=2)
