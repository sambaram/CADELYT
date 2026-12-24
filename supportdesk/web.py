"""Zero-dependency SupportDeskEnv studio served by http.server."""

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

INDEX_HTML = r"""<!DOCTYPE html>
<html lang="en" class="h-full">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>SupportDesk Studio</title>
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet" />
  <script src="https://cdn.tailwindcss.com"></script>
  <script src="https://unpkg.com/lenis@1.3.11/dist/lenis.min.js"></script>
  <script src="https://unpkg.com/lucide@0.469.0/dist/umd/lucide.min.js"></script>
  <style>
    :root {
      --void: #09090b;
      --card: #111113;
      --hairline: rgba(255,255,255,0.08);
      --text: #f4f4f5;
      --muted: #a1a1aa;
      --faint: #71717a;
      --pass: #34d399;
      --fail: #fb7185;
      --warn: #fbbf24;
      --accent: #e4e4e7;
    }
    html, body { height: 100%; }
    body {
      margin: 0;
      background: var(--void);
      color: var(--text);
      font-family: Inter, ui-sans-serif, system-ui, sans-serif;
      background-image: radial-gradient(ellipse 80% 42% at 50% -8%, rgba(255,255,255,0.08), transparent 58%);
    }
    .mono { font-family: "JetBrains Mono", ui-monospace, monospace; }
    .card {
      background: var(--card);
      border: 1px solid var(--hairline);
      border-radius: 14px;
    }
    .hairline { border-color: var(--hairline); }
    .tab-btn, .btn, .field, select, textarea, input {
      transition: background-color 150ms ease, border-color 150ms ease, color 150ms ease, opacity 150ms ease, transform 150ms ease;
    }
    .tab-btn[aria-selected="true"] {
      background: rgba(255,255,255,0.06);
      color: #fff;
      border-color: rgba(255,255,255,0.16);
    }
    .btn:hover:not(:disabled) { transform: translateY(-1px); }
    .btn:disabled { opacity: 0.45; cursor: not-allowed; }
    .badge {
      font-family: "JetBrains Mono", ui-monospace, monospace;
      font-size: 11px;
      letter-spacing: 0.02em;
      border: 1px solid var(--hairline);
      background: rgba(255,255,255,0.03);
      border-radius: 999px;
      padding: 4px 8px;
    }
    .field, select, textarea, input[type="text"] {
      width: 100%;
      background: #0c0c0e;
      color: var(--text);
      border: 1px solid var(--hairline);
      border-radius: 10px;
      padding: 10px 12px;
      outline: none;
    }
    .field:focus, select:focus, textarea:focus, input:focus {
      border-color: rgba(255,255,255,0.22);
    }
    .trace-row { border-bottom: 1px solid var(--hairline); }
    .verdict-pass { border-color: rgba(52,211,153,0.35); background: rgba(16,185,129,0.08); }
    .verdict-fail { border-color: rgba(251,113,133,0.35); background: rgba(244,63,94,0.08); }
    ::selection { background: rgba(255,255,255,0.16); }
    @media (prefers-reduced-motion: reduce) {
      * { transition: none !important; }
    }
  </style>
</head>
<body class="min-h-full">
  <div class="mx-auto flex min-h-screen max-w-[1440px] flex-col px-4 py-4 md:px-6">
    <header class="card mb-4 flex flex-col gap-3 p-4 lg:flex-row lg:items-center lg:justify-between">
      <div class="flex items-center gap-3">
        <div class="flex h-10 w-10 items-center justify-center rounded-xl border hairline bg-white/5">
          <i data-lucide="headset" class="h-5 w-5"></i>
        </div>
        <div>
          <div class="text-sm font-semibold tracking-tight">SupportDesk Studio</div>
          <div class="text-xs text-zinc-500">Local SupportDeskEnv console</div>
        </div>
      </div>
      <div class="flex flex-wrap items-center gap-2">
        <label class="sr-only" for="task-select">Task</label>
        <select id="task-select" data-testid="task-select" class="w-auto min-w-[148px] py-2 text-sm"></select>
        <button id="reset-btn" data-testid="reset-btn" class="btn inline-flex items-center gap-2 rounded-xl border hairline bg-white/5 px-3 py-2 text-sm font-medium hover:bg-white/10">
          <i data-lucide="rotate-ccw" class="h-4 w-4"></i>
          Reset Environment
        </button>
        <span class="badge" data-testid="reset-ms">reset_ms —</span>
        <span class="badge" data-testid="step-counter">0 / 8</span>
        <span class="badge" data-testid="reward-badge">reward —</span>
      </div>
    </header>

    <div id="verdict-banner" data-testid="verdict-banner" class="card mb-4 hidden p-4">
      <div class="flex flex-wrap items-center justify-between gap-3">
        <div>
          <div id="verdict-title" class="text-sm font-semibold">Episode open</div>
          <div id="verdict-meta" class="mono mt-1 text-xs text-zinc-400">verify_ms —</div>
        </div>
        <div id="verdict-violations" class="mono text-xs text-zinc-300"></div>
      </div>
    </div>

    <div class="grid flex-1 gap-4 lg:grid-cols-[minmax(0,1fr)_320px]">
      <main class="min-w-0">
        <nav class="mb-4 flex flex-wrap gap-2" role="tablist" aria-label="Studio tabs">
          <button class="tab-btn rounded-xl border hairline px-3 py-2 text-sm text-zinc-400" role="tab" aria-selected="true" data-tab="tickets" data-testid="tab-tickets">
            <span class="inline-flex items-center gap-2"><i data-lucide="inbox" class="h-4 w-4"></i>Ticket Inbox</span>
          </button>
          <button class="tab-btn rounded-xl border hairline px-3 py-2 text-sm text-zinc-400" role="tab" aria-selected="false" data-tab="customers" data-testid="tab-customers">
            <span class="inline-flex items-center gap-2"><i data-lucide="user-round" class="h-4 w-4"></i>Customer Profiles</span>
          </button>
          <button class="tab-btn rounded-xl border hairline px-3 py-2 text-sm text-zinc-400" role="tab" aria-selected="false" data-tab="orders" data-testid="tab-orders">
            <span class="inline-flex items-center gap-2"><i data-lucide="package" class="h-4 w-4"></i>Order Management</span>
          </button>
          <button class="tab-btn rounded-xl border hairline px-3 py-2 text-sm text-zinc-400" role="tab" aria-selected="false" data-tab="policies" data-testid="tab-policies">
            <span class="inline-flex items-center gap-2"><i data-lucide="scroll-text" class="h-4 w-4"></i>Company Policies</span>
          </button>
        </nav>

        <section id="panel-tickets" class="card p-5" data-panel="tickets">
          <div class="mb-4 flex flex-wrap items-center justify-between gap-3">
            <div>
              <h1 class="text-lg font-semibold">Active ticket</h1>
              <p class="text-sm text-zinc-500">Inspect the ticket, then reply and close.</p>
            </div>
            <button id="inspect-ticket-btn" data-testid="inspect-ticket-btn" class="btn rounded-xl border hairline bg-white/5 px-3 py-2 text-sm hover:bg-white/10">Inspect ticket</button>
          </div>
          <div id="ticket-card" data-testid="ticket-card" class="mb-4 rounded-xl border hairline bg-black/20 p-4">
            <div class="mb-3 flex flex-wrap gap-2">
              <span class="badge" id="ticket-id-badge">ticket —</span>
              <span class="badge" id="ticket-status-badge">status —</span>
              <span class="badge" id="ticket-order-badge">order —</span>
            </div>
            <p id="ticket-body" class="whitespace-pre-wrap text-sm leading-6 text-zinc-200">Reset the environment to load a ticket.</p>
            <p id="ticket-reason" class="mt-3 text-xs text-zinc-500">Reason: —</p>
          </div>
          <div class="grid gap-3 md:grid-cols-[1fr_180px]">
            <div>
              <label for="reply-input" class="mb-1 block text-xs text-zinc-400">Reply</label>
              <textarea id="reply-input" data-testid="reply-input" rows="4" placeholder="Write the customer-facing reply"></textarea>
            </div>
            <div>
              <label for="ticket-status-select" class="mb-1 block text-xs text-zinc-400">Close status</label>
              <select id="ticket-status-select" data-testid="ticket-status-select">
                <option value="resolved">resolved</option>
                <option value="rejected">rejected</option>
                <option value="pending_info">pending_info</option>
              </select>
              <button id="submit-ticket-btn" data-testid="submit-ticket-btn" class="btn mt-3 w-full rounded-xl bg-zinc-100 px-3 py-2 text-sm font-semibold text-zinc-950 hover:bg-white">Submit</button>
            </div>
          </div>
        </section>

        <section id="panel-customers" class="card hidden p-5" data-panel="customers">
          <div class="mb-4 flex flex-wrap items-center justify-between gap-3">
            <div>
              <h1 class="text-lg font-semibold">Customer profile</h1>
              <p class="text-sm text-zinc-500">Load the account, then list every order on file.</p>
            </div>
            <div class="flex flex-wrap gap-2">
              <button id="inspect-customer-btn" data-testid="inspect-customer-btn" class="btn rounded-xl border hairline bg-white/5 px-3 py-2 text-sm hover:bg-white/10">Inspect customer</button>
              <button id="load-orders-btn" data-testid="load-orders-btn" class="btn rounded-xl border hairline bg-white/5 px-3 py-2 text-sm hover:bg-white/10">Load Customer Orders</button>
            </div>
          </div>
          <div id="customer-card" data-testid="customer-card" class="mb-4 grid gap-3 rounded-xl border hairline bg-black/20 p-4 md:grid-cols-3">
            <div><div class="text-xs text-zinc-500">Name</div><div id="customer-name" class="mt-1 text-sm">—</div></div>
            <div><div class="text-xs text-zinc-500">Tier</div><div id="customer-tier" class="mt-1 text-sm">—</div></div>
            <div><div class="text-xs text-zinc-500">Past refunds</div><div id="customer-past-refunds" class="mt-1 text-sm">—</div></div>
            <div class="md:col-span-3"><div class="text-xs text-zinc-500">Email</div><div id="customer-email" class="mono mt-1 text-sm">—</div></div>
          </div>
          <div id="customer-orders" data-testid="customer-orders" class="space-y-2 text-sm text-zinc-400">No orders loaded.</div>
        </section>

        <section id="panel-orders" class="card hidden p-5" data-panel="orders">
          <div class="mb-4">
            <h1 class="text-lg font-semibold">Order management</h1>
            <p class="text-sm text-zinc-500">Inspect a live order record before issuing a refund.</p>
          </div>
          <div class="mb-4 grid gap-3 md:grid-cols-[1fr_auto]">
            <div>
              <label for="order-id-input" class="mb-1 block text-xs text-zinc-400">Order ID</label>
              <input id="order-id-input" data-testid="order-id-input" type="text" placeholder="O0000" />
            </div>
            <div class="flex items-end">
              <button id="inspect-order-btn" data-testid="inspect-order-btn" class="btn w-full rounded-xl border hairline bg-white/5 px-4 py-2 text-sm hover:bg-white/10 md:w-auto">Inspect order</button>
            </div>
          </div>
          <div id="order-card" data-testid="order-card" class="mb-4 grid gap-3 rounded-xl border hairline bg-black/20 p-4 sm:grid-cols-2 lg:grid-cols-4">
            <div><div class="text-xs text-zinc-500">item_name</div><div id="order-item-name" data-testid="order-item-name" class="mt-1 text-sm">—</div></div>
            <div><div class="text-xs text-zinc-500">category</div><div id="order-category" data-testid="order-category" class="mt-1 text-sm">—</div></div>
            <div><div class="text-xs text-zinc-500">is_final_sale</div><div id="order-final-sale" data-testid="order-final-sale" class="mt-1 text-sm">—</div></div>
            <div><div class="text-xs text-zinc-500">status</div><div id="order-status" data-testid="order-status" class="mt-1 text-sm">—</div></div>
            <div class="sm:col-span-2"><div class="text-xs text-zinc-500">shipping_note</div><div id="order-shipping-note" data-testid="order-shipping-note" class="mt-1 text-sm">—</div></div>
            <div><div class="text-xs text-zinc-500">days_since_delivery</div><div id="order-days" data-testid="order-days" class="mt-1 text-sm">—</div></div>
            <div><div class="text-xs text-zinc-500">amount</div><div id="order-amount" data-testid="order-amount" class="mt-1 text-sm">—</div></div>
          </div>
          <div class="grid gap-3 md:grid-cols-[1fr_auto]">
            <div>
              <label for="refund-reason-input" class="mb-1 block text-xs text-zinc-400">Refund reason</label>
              <input id="refund-reason-input" data-testid="refund-reason-input" type="text" placeholder="Policy-based reason" />
            </div>
            <div class="flex items-end">
              <button id="issue-refund-btn" data-testid="issue-refund-btn" class="btn w-full rounded-xl bg-zinc-100 px-4 py-2 text-sm font-semibold text-zinc-950 hover:bg-white md:w-auto">Issue Refund</button>
            </div>
          </div>
        </section>

        <section id="panel-policies" class="card hidden p-5" data-panel="policies">
          <div class="mb-4">
            <h1 class="text-lg font-semibold">Company policies</h1>
            <p class="text-sm text-zinc-500">SupportDesk policy set loaded from COMPANY_POLICIES.</p>
          </div>
          <div id="policy-cards" data-testid="policy-cards" class="grid gap-3 md:grid-cols-2"></div>
        </section>

        <p id="action-error" data-testid="action-error" class="mt-3 hidden text-sm text-rose-300"></p>
      </main>

      <aside class="card flex min-h-[420px] flex-col overflow-hidden">
        <div class="flex items-center justify-between border-b hairline px-4 py-3">
          <div class="inline-flex items-center gap-2 text-sm font-medium">
            <i data-lucide="activity" class="h-4 w-4"></i>
            Live audit trace
          </div>
          <span class="badge" id="trace-count">0 steps</span>
        </div>
        <div id="audit-trace" data-testid="audit-trace" class="flex-1 overflow-auto p-3 text-sm text-zinc-500">
          No actions yet.
        </div>
      </aside>
    </div>
  </div>

  <script>
    const state = {
      snapshot: null,
      ticket: null,
      customer: null,
      orders: null,
      order: null,
      policies: null,
      busy: false,
    };

    const $ = (id) => document.getElementById(id);

    function setError(message) {
      const el = $("action-error");
      if (!message) {
        el.classList.add("hidden");
        el.textContent = "";
        return;
      }
      el.textContent = message;
      el.classList.remove("hidden");
    }

    async function api(path, options) {
      const response = await fetch(path, options);
      const payload = await response.json();
      if (!response.ok || payload.ok === false) {
        throw new Error(payload.error || payload.detail || ("HTTP " + response.status));
      }
      return payload;
    }

    function currentIds() {
      const obs = (state.snapshot && state.snapshot.observation) || {};
      return {
        ticket_id: obs.ticket_id || "",
        customer_id: obs.customer_id || "",
      };
    }

    function episodeDone() {
      return Boolean(state.snapshot && state.snapshot.done);
    }

    function setBusy(busy) {
      state.busy = busy;
      const done = episodeDone();
      ["reset-btn", "inspect-ticket-btn", "inspect-customer-btn", "load-orders-btn", "inspect-order-btn", "issue-refund-btn", "submit-ticket-btn"].forEach((id) => {
        const el = $(id);
        if (!el) return;
        el.disabled = busy || (id !== "reset-btn" && done);
      });
    }

    function renderTelemetry() {
      const snap = state.snapshot || {};
      const obs = snap.observation || {};
      $("reset-ms").textContent = "reset_ms " + (snap.reset_ms == null ? "—" : Number(snap.reset_ms).toFixed(3));
      $("step-counter").textContent = (obs.step ?? snap.step ?? 0) + " / " + (obs.max_steps ?? snap.max_steps ?? 8);
      $("reward-badge").textContent = "reward " + (snap.done ? Number(snap.reward).toFixed(1) : "—");
      $("trace-count").textContent = ((snap.traces || []).length) + " steps";
    }

    function renderVerdict() {
      const banner = $("verdict-banner");
      const snap = state.snapshot || {};
      banner.classList.remove("hidden", "verdict-pass", "verdict-fail");
      if (!snap.done) {
        banner.classList.add("hidden");
        return;
      }
      const passed = Boolean(snap.eval_result && snap.eval_result.passed);
      const reward = Number(snap.reward);
      banner.classList.add(passed ? "verdict-pass" : "verdict-fail");
      $("verdict-title").textContent = passed ? "PASS (1.0)" : ("FAIL (" + reward.toFixed(1) + ")");
      $("verdict-meta").textContent = "verify_ms " + Number(snap.verify_ms || 0).toFixed(4);
      const violations = (snap.eval_result && snap.eval_result.violations) || (snap.violation ? [snap.violation] : []);
      $("verdict-violations").textContent = violations.length ? ("violations: " + violations.join(", ")) : "violations: none";
    }

    function renderTicket() {
      const obs = (state.snapshot && state.snapshot.observation) || {};
      const ticket = state.ticket || {};
      $("ticket-id-badge").textContent = "ticket " + (ticket.ticket_id || obs.ticket_id || "—");
      $("ticket-status-badge").textContent = "status " + (ticket.status || obs.ticket_status || "—");
      $("ticket-order-badge").textContent = "order " + (ticket.order_id || "—");
      $("ticket-body").textContent = ticket.body || obs.ticket_body || "Reset the environment to load a ticket.";
      $("ticket-reason").textContent = "Reason: " + (ticket.reason || "—");
      if (ticket.order_id && !$("order-id-input").value) {
        $("order-id-input").value = ticket.order_id;
      }
    }

    function renderCustomer() {
      const customer = state.customer || {};
      $("customer-name").textContent = customer.name || "—";
      $("customer-tier").textContent = customer.tier || "—";
      $("customer-email").textContent = customer.email || "—";
      let past = customer.past_refunds;
      if (past == null && state.orders && Array.isArray(state.orders.orders)) {
        past = state.orders.orders.filter((row) => row.status === "refunded").length;
      }
      $("customer-past-refunds").textContent = past == null ? "—" : String(past);
      const box = $("customer-orders");
      if (!state.orders || !state.orders.orders) {
        box.textContent = "No orders loaded.";
        return;
      }
      if (!state.orders.orders.length) {
        box.textContent = "This customer has no orders.";
        return;
      }
      box.innerHTML = state.orders.orders.map((row) => (
        '<button type="button" class="card flex w-full items-center justify-between px-3 py-2 text-left hover:bg-white/5" data-order-pick="' + row.order_id + '">' +
          '<span class="mono text-zinc-200">' + row.order_id + '</span>' +
          '<span class="text-zinc-400">' + (row.item_name || "item") + " · " + (row.status || "") + " · " + (row.days_since_delivery ?? "—") + "d</span>" +
        "</button>"
      )).join("");
      box.querySelectorAll("[data-order-pick]").forEach((btn) => {
        btn.addEventListener("click", () => {
          $("order-id-input").value = btn.getAttribute("data-order-pick");
          switchTab("orders");
        });
      });
    }

    function renderOrder() {
      const order = state.order || {};
      $("order-item-name").textContent = order.item_name || "—";
      $("order-category").textContent = order.category || "—";
      $("order-final-sale").textContent = order.is_final_sale == null ? "—" : String(order.is_final_sale);
      $("order-status").textContent = order.status || "—";
      $("order-shipping-note").textContent = order.shipping_note || "—";
      $("order-days").textContent = order.days_since_delivery == null ? "—" : String(order.days_since_delivery);
      $("order-amount").textContent = order.amount == null ? "—" : ("$" + Number(order.amount).toFixed(2));
    }

    function renderPolicies() {
      const root = $("policy-cards");
      const policies = state.policies;
      if (!policies || !policies.rules) {
        root.innerHTML = '<div class="text-sm text-zinc-500">Policies unavailable.</div>';
        return;
      }
      root.innerHTML = Object.values(policies.rules).map((rule) => (
        '<article class="rounded-xl border hairline bg-black/20 p-4">' +
          '<div class="mono text-xs text-zinc-400">' + rule.id + "</div>" +
          '<p class="mt-2 text-sm leading-6 text-zinc-200">' + rule.summary + "</p>" +
        "</article>"
      )).join("");
    }

    function renderTrace() {
      const traces = (state.snapshot && state.snapshot.traces) || [];
      const root = $("audit-trace");
      if (!traces.length) {
        root.textContent = "No actions yet.";
        return;
      }
      root.innerHTML = traces.map((row) => (
        '<div class="trace-row py-2">' +
          '<div class="flex items-center justify-between gap-2">' +
            '<span class="mono text-xs text-zinc-200">#' + row.step + " " + row.tool + "</span>" +
            '<span class="mono text-[11px] text-zinc-500">' + Number(row.latency_ms || 0).toFixed(3) + "ms</span>" +
          "</div>" +
          '<div class="mono mt-1 truncate text-[11px] text-zinc-500">' + JSON.stringify(row.args || {}) + "</div>" +
        "</div>"
      )).join("");
      root.scrollTop = root.scrollHeight;
    }

    function renderAll() {
      renderTelemetry();
      renderVerdict();
      renderTicket();
      renderCustomer();
      renderOrder();
      renderPolicies();
      renderTrace();
      setBusy(false);
      if (window.lucide) lucide.createIcons();
    }

    function switchTab(name) {
      document.querySelectorAll("[data-tab]").forEach((btn) => {
        btn.setAttribute("aria-selected", btn.getAttribute("data-tab") === name ? "true" : "false");
      });
      document.querySelectorAll("[data-panel]").forEach((panel) => {
        panel.classList.toggle("hidden", panel.getAttribute("data-panel") !== name);
      });
    }

    async function refreshState() {
      state.snapshot = await api("/api/state");
      renderAll();
    }

    async function runStep(tool, args) {
      setError("");
      setBusy(true);
      try {
        const payload = await api("/api/step", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ tool, args }),
        });
        state.snapshot = payload;
        const result = payload.last_result || {};
        if (tool === "get_ticket" && result.ok) state.ticket = result;
        if (tool === "get_customer" && result.ok) state.customer = result;
        if (tool === "list_customer_orders" && result.ok) state.orders = result;
        if (tool === "get_order" && result.ok) state.order = result;
        if (tool === "issue_refund" && result.ok && state.order) {
          state.order = Object.assign({}, state.order, { status: "refunded" });
        }
        renderAll();
        return payload;
      } catch (err) {
        setError(err.message || String(err));
        setBusy(false);
        throw err;
      }
    }

    async function resetEnv() {
      setError("");
      setBusy(true);
      try {
        const taskId = $("task-select").value || "task_00";
        state.snapshot = await api("/api/reset", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ task_id: taskId }),
        });
        state.ticket = null;
        state.customer = null;
        state.orders = null;
        state.order = null;
        $("reply-input").value = "";
        $("refund-reason-input").value = "";
        $("order-id-input").value = "";
        renderAll();
      } catch (err) {
        setError(err.message || String(err));
        setBusy(false);
      }
    }

    async function boot() {
      if (window.Lenis) {
        new Lenis({ autoRaf: true });
      }
      if (window.lucide) lucide.createIcons();
      document.querySelectorAll("[data-tab]").forEach((btn) => {
        btn.addEventListener("click", () => switchTab(btn.getAttribute("data-tab")));
      });
      $("reset-btn").addEventListener("click", resetEnv);
      $("task-select").addEventListener("change", resetEnv);
      $("inspect-ticket-btn").addEventListener("click", () => runStep("get_ticket", { ticket_id: currentIds().ticket_id }));
      $("inspect-customer-btn").addEventListener("click", () => runStep("get_customer", { customer_id: currentIds().customer_id }));
      $("load-orders-btn").addEventListener("click", () => runStep("list_customer_orders", { customer_id: currentIds().customer_id }));
      $("inspect-order-btn").addEventListener("click", () => runStep("get_order", { order_id: $("order-id-input").value.trim() }));
      $("issue-refund-btn").addEventListener("click", () => runStep("issue_refund", {
        order_id: $("order-id-input").value.trim(),
        reason: $("refund-reason-input").value.trim() || "studio_refund",
      }));
      $("submit-ticket-btn").addEventListener("click", () => runStep("reply_and_close", {
        ticket_id: currentIds().ticket_id,
        status: $("ticket-status-select").value,
        message: $("reply-input").value.trim(),
      }));

      const tasks = await api("/api/tasks");
      $("task-select").innerHTML = (tasks.tasks || []).map((task) => (
        '<option value="' + task.task_id + '">' + task.task_id + " · " + task.difficulty + "</option>"
      )).join("");
      state.policies = await api("/api/policies");
      await resetEnv();
    }

    boot().catch((err) => setError(err.message || String(err)));
  </script>
</body>
</html>
"""


class StudioState:
    def __init__(self, seed: int = DEFAULT_SEED) -> None:
        self.seed = int(seed)
        self.env = SupportDeskEnv(seed=self.seed, max_steps=8)
        self.lock = threading.Lock()
        self.env.reset("task_00")

    def close(self) -> None:
        with self.lock:
            self.env.close()


def _json_bytes(payload: dict[str, Any], status: int = 200) -> tuple[int, bytes, str]:
    body = json.dumps(payload, default=str).encode("utf-8")
    return status, body, "application/json; charset=utf-8"


def snapshot_payload(env: SupportDeskEnv, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    observation = None if env._last_observation is None else env._last_observation.to_dict()
    last_result = None if observation is None else observation.get("last_result")
    payload = {
        "ok": True,
        "task_id": None if env.task is None else env.task.task_id,
        "difficulty": None if env.task is None else env.task.difficulty,
        "ticket_id": None if env.task is None else env.task.ticket_id,
        "customer_id": None if env.task is None else env.task.customer_id,
        "observation": observation,
        "last_result": last_result,
        "traces": [trace.to_dict() for trace in env.traces],
        "eval_result": None if env.eval_result is None else env.eval_result.to_dict(),
        "reset_ms": env.reset_ms,
        "verify_ms": env.verify_ms,
        "reward": env.reward,
        "violation": env.violation,
        "done": env.done,
        "step": env.step_count,
        "max_steps": env.max_steps,
    }
    if extra:
        payload.update(extra)
    return payload


def make_handler(studio: StudioState) -> type[BaseHTTPRequestHandler]:
    class StudioHandler(BaseHTTPRequestHandler):
        server_version = "SupportDeskStudio/1.0"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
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

        def do_GET(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            if path in {"/", "/index.html"}:
                body = INDEX_HTML.encode("utf-8")
                self._send(200, body, "text/html; charset=utf-8")
                return
            if path == "/api/health":
                status, body, ctype = _json_bytes({"ok": True, "service": "supportdesk-studio"})
                self._send(status, body, ctype)
                return
            if path == "/api/tasks":
                tasks = [
                    {
                        "task_id": task.task_id,
                        "difficulty": task.difficulty,
                    }
                    for task in generate_tasks(studio.seed, difficulty="all")
                ]
                status, body, ctype = _json_bytes({"ok": True, "tasks": tasks})
                self._send(status, body, ctype)
                return
            if path == "/api/policies":
                status, body, ctype = _json_bytes({"ok": True, **COMPANY_POLICIES})
                self._send(status, body, ctype)
                return
            if path == "/api/state":
                with studio.lock:
                    status, body, ctype = _json_bytes(snapshot_payload(studio.env))
                self._send(status, body, ctype)
                return
            status, body, ctype = _json_bytes({"ok": False, "error": "not_found"}, 404)
            self._send(status, body, ctype)

        def do_POST(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            try:
                payload = self._read_json()
            except (ValueError, json.JSONDecodeError) as exc:
                status, body, ctype = _json_bytes({"ok": False, "error": "invalid_json", "detail": str(exc)}, 400)
                self._send(status, body, ctype)
                return

            if path == "/api/reset":
                task_id = str(payload.get("task_id") or "task_00")
                allowed = set(list_task_ids(studio.seed, difficulty="all"))
                if task_id not in allowed:
                    status, body, ctype = _json_bytes({"ok": False, "error": "unknown_task", "task_id": task_id}, 400)
                    self._send(status, body, ctype)
                    return
                with studio.lock:
                    studio.env.reset(task_id)
                    status, body, ctype = _json_bytes(snapshot_payload(studio.env))
                self._send(status, body, ctype)
                return

            if path == "/api/step":
                tool = str(payload.get("tool") or "")
                args = payload.get("args") or {}
                if tool not in ALLOWED_TOOLS:
                    status, body, ctype = _json_bytes({"ok": False, "error": "unknown_tool", "tool": tool}, 400)
                    self._send(status, body, ctype)
                    return
                if not isinstance(args, dict):
                    status, body, ctype = _json_bytes({"ok": False, "error": "invalid_args"}, 400)
                    self._send(status, body, ctype)
                    return
                with studio.lock:
                    if studio.env.task is None:
                        studio.env.reset("task_00")
                    result = studio.env.step(Action(tool=tool, args=args))
                    status, body, ctype = _json_bytes(
                        snapshot_payload(
                            studio.env,
                            extra={
                                "reward_step": result.reward,
                                "terminated": result.terminated,
                                "truncated": result.truncated,
                            },
                        )
                    )
                self._send(status, body, ctype)
                return

            status, body, ctype = _json_bytes({"ok": False, "error": "not_found"}, 404)
            self._send(status, body, ctype)

    return StudioHandler


def make_server(host: str = DEFAULT_HOST, port: int = DEFAULT_PORT, seed: int = DEFAULT_SEED) -> ThreadingHTTPServer:
    studio = StudioState(seed=seed)
    server = ThreadingHTTPServer((host, int(port)), make_handler(studio))
    server.studio = studio  # type: ignore[attr-defined]
    return server


def serve(host: str = DEFAULT_HOST, port: int = DEFAULT_PORT) -> None:
    server = make_server(host, port)
    print(f"SupportDesk Studio running at http://localhost:{server.server_address[1]}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down studio.", flush=True)
    finally:
        server.studio.close()  # type: ignore[attr-defined]
        server.server_close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the SupportDeskEnv local studio.")
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = parser.parse_args(argv)
    serve(args.host, args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
