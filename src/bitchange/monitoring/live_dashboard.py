from __future__ import annotations

import json
import time
import urllib.parse
from collections import Counter
from dataclasses import asdict
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from bitchange.execution.live import (
    DEFAULT_ENV_PATH,
    DEFAULT_KILL_SWITCH_PATH,
    LiveBroker,
    LiveExecutionError,
)


DEFAULT_DASHBOARD_LOG = "runs/live_auto_decisions.jsonl"


class LiveDashboardState:
    def __init__(
        self,
        log_path: str | Path = DEFAULT_DASHBOARD_LOG,
        env_path: str | Path = DEFAULT_ENV_PATH,
        kill_switch_path: str | Path = DEFAULT_KILL_SWITCH_PATH,
        include_account: bool = True,
        max_lines: int = 2500,
        account_ttl_seconds: float = 10.0,
    ) -> None:
        self.log_path = Path(log_path)
        self.env_path = Path(env_path)
        self.kill_switch_path = Path(kill_switch_path)
        self.include_account = include_account
        self.max_lines = max(50, int(max_lines))
        self.account_ttl_seconds = max(2.0, float(account_ttl_seconds))
        self._account_cache: dict[str, Any] | None = None
        self._account_cache_at = 0.0

    def snapshot(self) -> dict[str, Any]:
        decisions, parse_errors = read_jsonl_tail(self.log_path, self.max_lines)
        now = time.time()
        latest_by_symbol: dict[str, dict[str, Any]] = {}
        event_stream = []
        live_orders = []
        raw_action_counts: Counter[str] = Counter()
        final_action_counts: Counter[str] = Counter()
        risk_counts: Counter[str] = Counter()
        reject_reasons: Counter[str] = Counter()
        order_counts: Counter[str] = Counter()
        price_points: dict[str, list[dict[str, float]]] = {}

        for row in decisions:
            symbol = str(row.get("symbol", "")).upper()
            intent = _dict(row.get("intent"))
            risk = _dict(row.get("risk"))
            live_execution = _dict(row.get("live_execution"))
            raw_action = str(intent.get("raw_action") or intent.get("action") or "UNKNOWN")
            final_action = str(intent.get("action") or "UNKNOWN")
            raw_action_counts[raw_action] += 1
            final_action_counts[final_action] += 1
            risk_counts["allowed" if risk.get("allowed") else "blocked"] += 1
            if risk.get("reason"):
                reject_reasons[compact_reason(str(risk.get("reason"))) or "Unknown"] += 1
            if live_execution:
                if live_execution.get("placed"):
                    order_counts["placed"] += 1
                    live_orders.append(row)
                elif live_execution.get("dry_run"):
                    order_counts["dry_run"] += 1
                elif live_execution.get("blocked"):
                    order_counts["live_blocked"] += 1

            if symbol:
                latest_by_symbol[symbol] = row
                ts = _float(row.get("timestamp"))
                price = _float(row.get("price"))
                if ts > 0 and price > 0:
                    price_points.setdefault(symbol, []).append({"t": ts, "p": price})

            event_stream.append(row)

        latest_rows = [
            _symbol_row(symbol, row, price_points.get(symbol, []))
            for symbol, row in sorted(latest_by_symbol.items())
        ]
        latest_rows.sort(
            key=lambda row: (
                row["state_rank"],
                -abs(row["return_10"]),
                row["symbol"],
            )
        )

        log_info = self._log_info(now)
        return {
            "generated_at": now,
            "generated_at_text": format_ts(now),
            "log": log_info,
            "account": self._account_snapshot(now),
            "summary": {
                "decisions_loaded": len(decisions),
                "parse_errors": parse_errors,
                "symbols": len(latest_by_symbol),
                "raw_actions": dict(raw_action_counts),
                "final_actions": dict(final_action_counts),
                "risk": dict(risk_counts),
                "orders": dict(order_counts),
                "top_reject_reasons": reject_reasons.most_common(8),
                "live_orders": len(live_orders),
            },
            "symbols": latest_rows,
            "events": [
                _event_row(row)
                for row in event_stream[-80:]
            ],
            "orders": [
                _order_row(row)
                for row in live_orders[-40:]
            ],
        }

    def _log_info(self, now: float) -> dict[str, Any]:
        if not self.log_path.exists():
            return {
                "path": str(self.log_path),
                "exists": False,
                "size": 0,
                "modified_at": None,
                "age_seconds": None,
                "fresh": False,
            }
        stat = self.log_path.stat()
        age = max(0.0, now - stat.st_mtime)
        return {
            "path": str(self.log_path),
            "exists": True,
            "size": stat.st_size,
            "modified_at": stat.st_mtime,
            "modified_at_text": format_ts(stat.st_mtime),
            "age_seconds": age,
            "fresh": age <= 90.0,
        }

    def _account_snapshot(self, now: float) -> dict[str, Any]:
        if not self.include_account:
            return {"enabled": False, "error": "", "data": None, "guard": None}
        if self._account_cache and now - self._account_cache_at <= self.account_ttl_seconds:
            return self._account_cache
        try:
            broker = LiveBroker.from_env(
                env_path=self.env_path,
                kill_switch_path=self.kill_switch_path,
            )
            account = broker.account_snapshot()
            guard = broker.guard.evaluate(account)
            payload = {
                "enabled": True,
                "error": "",
                "data": asdict(account),
                "guard": asdict(guard),
                "kill_switch_path": str(broker.guard.kill_switch_path),
                "kill_switch_active": broker.guard.kill_switch_path.exists(),
            }
        except (LiveExecutionError, OSError, ValueError) as exc:
            payload = {
                "enabled": True,
                "error": str(exc),
                "data": None,
                "guard": None,
                "kill_switch_path": str(self.kill_switch_path),
                "kill_switch_active": self.kill_switch_path.exists(),
            }
        self._account_cache = payload
        self._account_cache_at = now
        return payload


def read_jsonl_tail(
    log_path: str | Path,
    max_lines: int = 2500,
    max_bytes: int = 4_000_000,
) -> tuple[list[dict[str, Any]], int]:
    path = Path(log_path)
    if not path.exists():
        return [], 0
    size = path.stat().st_size
    with path.open("rb") as handle:
        if size > max_bytes:
            handle.seek(size - max_bytes)
            handle.readline()
        raw = handle.read().decode("utf-8", errors="replace")
    rows: list[dict[str, Any]] = []
    errors = 0
    for line in raw.splitlines()[-max_lines:]:
        if not line.strip():
            continue
        try:
            parsed = json.loads(line)
        except json.JSONDecodeError:
            errors += 1
            continue
        if isinstance(parsed, dict):
            rows.append(parsed)
    return rows, errors


def compact_reason(reason: str, limit: int = 120) -> str:
    text = " ".join(reason.split())
    if not text:
        return ""
    if len(text) <= limit:
        return text
    return text[: limit - 1].rstrip() + "..."


def serve_live_dashboard(
    log_path: str = DEFAULT_DASHBOARD_LOG,
    env_path: str = DEFAULT_ENV_PATH,
    kill_switch_path: str = DEFAULT_KILL_SWITCH_PATH,
    host: str = "127.0.0.1",
    port: int = 8787,
    include_account: bool = True,
    refresh_seconds: float = 3.0,
) -> None:
    state = LiveDashboardState(
        log_path=log_path,
        env_path=env_path,
        kill_switch_path=kill_switch_path,
        include_account=include_account,
    )
    html = dashboard_html(refresh_seconds=refresh_seconds)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path == "/":
                self._send_text(html, "text/html; charset=utf-8")
                return
            if parsed.path == "/api/state":
                self._send_json(state.snapshot())
                return
            if parsed.path == "/healthz":
                self._send_json({"ok": True, "time": time.time()})
                return
            self.send_error(HTTPStatus.NOT_FOUND, "Not found")

        def _send_json(self, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_text(self, text: str, content_type: str) -> None:
            body = text.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", content_type)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer((host, int(port)), Handler)
    print(f"live_dashboard=http://{host}:{int(port)}")
    print(f"log={log_path}")
    print(f"account_read={include_account}")
    server.serve_forever()


def _symbol_row(symbol: str, row: dict[str, Any], points: list[dict[str, float]]) -> dict[str, Any]:
    features = _dict(row.get("features"))
    prediction = _dict(row.get("prediction"))
    intent = _dict(row.get("intent"))
    risk = _dict(row.get("risk"))
    derivatives = _dict(row.get("derivatives"))
    live_execution = _dict(row.get("live_execution"))
    raw_action = str(intent.get("raw_action") or intent.get("action") or "UNKNOWN")
    final_action = str(intent.get("action") or "UNKNOWN")
    reason = str(intent.get("reason") or risk.get("reason") or "")
    live_state = "none"
    if live_execution.get("placed"):
        live_state = "placed"
    elif live_execution.get("dry_run"):
        live_state = "dry_run"
    elif live_execution.get("blocked"):
        live_state = "blocked"
    state_rank = 2
    if live_state == "placed":
        state_rank = 0
    elif final_action.startswith("OPEN") or risk.get("allowed"):
        state_rank = 1
    elif raw_action.startswith("OPEN"):
        state_rank = 2
    else:
        state_rank = 3
    return {
        "symbol": symbol,
        "timestamp": _float(row.get("timestamp")),
        "time": format_ts(_float(row.get("timestamp"))),
        "price": _float(row.get("price")),
        "return_1": _float(features.get("return_1")),
        "return_3": _float(features.get("return_3")),
        "return_10": _float(features.get("return_10")),
        "trend_strength": _float(features.get("trend_strength")),
        "trend_quality": _float(features.get("trend_quality")),
        "whipsaw_score": _float(features.get("whipsaw_score")),
        "range_position": _float(features.get("range_position")),
        "confidence": _float(intent.get("confidence") or prediction.get("confidence")),
        "expected_return": _float(prediction.get("expected_return")),
        "score": _float(intent.get("opportunity_score")),
        "tier": str(intent.get("opportunity_tier") or ""),
        "raw_action": raw_action,
        "final_action": final_action,
        "risk_allowed": bool(risk.get("allowed")),
        "live_state": live_state,
        "reason": compact_reason(reason, 220),
        "oi_change": _optional_float(derivatives.get("open_interest_change_pct")),
        "funding": _optional_float(derivatives.get("funding_rate")),
        "taker": _optional_float(derivatives.get("taker_buy_sell_ratio")),
        "long_short": _optional_float(derivatives.get("global_long_short_ratio")),
        "coin_type": str(_dict(row.get("coin_type")).get("coin_type") or ""),
        "regime": str(features.get("market_regime") or ""),
        "spark": points[-36:],
        "state_rank": state_rank,
    }


def _event_row(row: dict[str, Any]) -> dict[str, Any]:
    intent = _dict(row.get("intent"))
    risk = _dict(row.get("risk"))
    live_execution = _dict(row.get("live_execution"))
    reason = str(intent.get("reason") or risk.get("reason") or "")
    return {
        "step": row.get("step"),
        "time": format_ts(_float(row.get("timestamp"))),
        "symbol": str(row.get("symbol") or ""),
        "price": _float(row.get("price")),
        "raw_action": str(intent.get("raw_action") or intent.get("action") or ""),
        "final_action": str(intent.get("action") or ""),
        "confidence": _float(intent.get("confidence")),
        "score": _float(intent.get("opportunity_score")),
        "risk_allowed": bool(risk.get("allowed")),
        "live_state": (
            "placed"
            if live_execution.get("placed")
            else "dry_run"
            if live_execution.get("dry_run")
            else "blocked"
            if live_execution.get("blocked")
            else "none"
        ),
        "reason": compact_reason(reason, 180),
    }


def _order_row(row: dict[str, Any]) -> dict[str, Any]:
    live_execution = _dict(row.get("live_execution"))
    intent = _dict(row.get("intent"))
    entry = _dict(live_execution.get("entry"))
    order = _dict(entry.get("order"))
    return {
        "time": format_ts(_float(row.get("timestamp"))),
        "symbol": str(row.get("symbol") or ""),
        "action": str(intent.get("action") or intent.get("raw_action") or ""),
        "quantity": _float(order.get("quantity")),
        "price": _float(row.get("price")),
        "status": str(order.get("status") or ""),
        "reason": str(live_execution.get("reason") or ""),
    }


def _dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _float(value: Any) -> float:
    parsed = _optional_float(value)
    return parsed if parsed is not None else 0.0


def _optional_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def format_ts(timestamp: float | int | None) -> str:
    if not timestamp:
        return ""
    try:
        return datetime.fromtimestamp(float(timestamp)).strftime("%H:%M:%S")
    except (OSError, ValueError, OverflowError):
        return ""


def dashboard_html(refresh_seconds: float = 3.0) -> str:
    refresh_ms = max(1000, int(float(refresh_seconds) * 1000))
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Bitchange Live Monitor</title>
  <style>
    :root {{
      color-scheme: dark;
      --bg: oklch(19% 0.012 80);
      --panel: oklch(24% 0.014 78);
      --panel-2: oklch(28% 0.016 78);
      --line: oklch(38% 0.018 78);
      --text: oklch(89% 0.012 80);
      --muted: oklch(68% 0.018 80);
      --faint: oklch(49% 0.016 80);
      --green: oklch(77% 0.14 156);
      --red: oklch(70% 0.16 24);
      --amber: oklch(79% 0.13 78);
      --cyan: oklch(76% 0.12 205);
      --violet: oklch(74% 0.12 292);
      --shadow: 0 16px 40px oklch(10% 0.01 80 / 0.32);
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      background: var(--bg);
      color: var(--text);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", system-ui, sans-serif;
      font-size: 14px;
      letter-spacing: 0;
    }}
    .shell {{
      min-height: 100vh;
      display: grid;
      grid-template-rows: auto 1fr;
    }}
    header {{
      display: grid;
      grid-template-columns: 1fr auto;
      gap: 18px;
      align-items: center;
      padding: 18px 22px 14px;
      border-bottom: 1px solid var(--line);
      background: oklch(21% 0.012 80);
      position: sticky;
      top: 0;
      z-index: 10;
    }}
    h1 {{
      margin: 0;
      font-size: 20px;
      line-height: 1.2;
      font-weight: 680;
    }}
    .subline {{
      margin-top: 5px;
      color: var(--muted);
      display: flex;
      gap: 14px;
      flex-wrap: wrap;
    }}
    .status-strip {{
      display: flex;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
      justify-content: end;
    }}
    .pill {{
      display: inline-flex;
      align-items: center;
      min-height: 26px;
      padding: 4px 9px;
      border: 1px solid var(--line);
      border-radius: 999px;
      color: var(--muted);
      background: var(--panel);
      white-space: nowrap;
    }}
    .pill.good {{ color: var(--green); border-color: oklch(55% 0.09 156); }}
    .pill.bad {{ color: var(--red); border-color: oklch(55% 0.10 24); }}
    .pill.warn {{ color: var(--amber); border-color: oklch(55% 0.10 78); }}
    main {{
      padding: 18px 22px 26px;
      display: grid;
      grid-template-columns: minmax(0, 1.35fr) minmax(360px, 0.65fr);
      gap: 16px;
      align-items: start;
    }}
    .left, .right {{
      display: grid;
      gap: 16px;
    }}
    .metrics {{
      display: grid;
      grid-template-columns: repeat(5, minmax(128px, 1fr));
      gap: 10px;
    }}
    .metric, .panel {{
      border: 1px solid var(--line);
      border-radius: 6px;
      background: var(--panel);
      box-shadow: var(--shadow);
    }}
    .metric {{
      padding: 11px 12px;
      min-height: 74px;
    }}
    .metric .label {{
      color: var(--muted);
      font-size: 12px;
      line-height: 1.2;
    }}
    .metric .value {{
      margin-top: 8px;
      font-size: 22px;
      line-height: 1.1;
      font-weight: 700;
      font-variant-numeric: tabular-nums;
    }}
    .metric .note {{
      margin-top: 5px;
      color: var(--faint);
      font-size: 12px;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }}
    .panel {{
      overflow: hidden;
    }}
    .panel-head {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      padding: 12px 14px;
      border-bottom: 1px solid var(--line);
      background: var(--panel-2);
    }}
    .panel-title {{
      font-weight: 650;
      font-size: 13px;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--muted);
    }}
    .panel-body {{
      padding: 0;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      table-layout: fixed;
    }}
    th, td {{
      padding: 9px 10px;
      border-bottom: 1px solid oklch(34% 0.015 78);
      vertical-align: middle;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
      font-variant-numeric: tabular-nums;
    }}
    th {{
      color: var(--muted);
      font-size: 11px;
      font-weight: 650;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      background: oklch(23% 0.012 80);
    }}
    tr:last-child td {{ border-bottom: 0; }}
    tbody tr:hover {{ background: oklch(29% 0.015 80); }}
    .symbol {{
      font-weight: 700;
      color: var(--text);
    }}
    .num.pos, .side.long {{ color: var(--green); }}
    .num.neg, .side.short {{ color: var(--red); }}
    .num.flat {{ color: var(--muted); }}
    .state {{
      display: inline-flex;
      align-items: center;
      height: 22px;
      padding: 2px 7px;
      border-radius: 999px;
      border: 1px solid var(--line);
      color: var(--muted);
      background: oklch(21% 0.012 80);
    }}
    .state.open {{ color: var(--cyan); border-color: oklch(57% 0.10 205); }}
    .state.placed {{ color: var(--green); border-color: oklch(55% 0.10 156); }}
    .state.rejected {{ color: var(--amber); border-color: oklch(56% 0.10 78); }}
    .bars {{
      display: grid;
      gap: 9px;
      padding: 14px;
    }}
    .bar-row {{
      display: grid;
      grid-template-columns: 92px 1fr 46px;
      gap: 10px;
      align-items: center;
    }}
    .bar-label {{
      color: var(--muted);
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }}
    .bar-track {{
      height: 8px;
      border-radius: 999px;
      background: oklch(18% 0.01 80);
      overflow: hidden;
      border: 1px solid oklch(34% 0.015 78);
    }}
    .bar-fill {{
      height: 100%;
      width: 0;
      background: var(--cyan);
    }}
    .event-list {{
      max-height: 520px;
      overflow: auto;
    }}
    .event {{
      display: grid;
      grid-template-columns: 70px 82px 88px minmax(0, 1fr);
      gap: 10px;
      align-items: center;
      padding: 10px 12px;
      border-bottom: 1px solid oklch(34% 0.015 78);
    }}
    .event:last-child {{ border-bottom: 0; }}
    .time, .muted {{
      color: var(--muted);
    }}
    .reason {{
      color: var(--muted);
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }}
    .spark {{
      width: 82px;
      height: 26px;
      display: block;
    }}
    .empty {{
      padding: 24px 14px;
      color: var(--muted);
    }}
    .error {{
      color: var(--red);
    }}
    @media (max-width: 1180px) {{
      main {{
        grid-template-columns: 1fr;
      }}
      .metrics {{
        grid-template-columns: repeat(3, minmax(120px, 1fr));
      }}
      .right {{
        grid-template-columns: 1fr;
      }}
    }}
    @media (max-width: 720px) {{
      header {{
        grid-template-columns: 1fr;
      }}
      .status-strip {{
        justify-content: start;
      }}
      main {{
        padding: 12px;
      }}
      .metrics {{
        grid-template-columns: repeat(2, minmax(0, 1fr));
      }}
      th:nth-child(5), td:nth-child(5),
      th:nth-child(6), td:nth-child(6),
      th:nth-child(9), td:nth-child(9) {{
        display: none;
      }}
      .event {{
        grid-template-columns: 62px 76px minmax(0, 1fr);
      }}
      .event .event-score {{
        display: none;
      }}
    }}
  </style>
</head>
<body>
  <div class="shell">
    <header>
      <div>
        <h1>Bitchange Live Monitor</h1>
        <div class="subline">
          <span id="log-path">log</span>
          <span id="refresh-time">refresh</span>
        </div>
      </div>
      <div class="status-strip">
        <span class="pill" id="guard-pill">guard</span>
        <span class="pill" id="fresh-pill">log</span>
        <span class="pill" id="kill-pill">kill switch</span>
      </div>
    </header>
    <main>
      <section class="left">
        <div class="metrics">
          <div class="metric"><div class="label">Wallet</div><div class="value" id="wallet">n/a</div><div class="note" id="wallet-note">USDT-M</div></div>
          <div class="metric"><div class="label">Available</div><div class="value" id="available">n/a</div><div class="note">margin</div></div>
          <div class="metric"><div class="label">Positions</div><div class="value" id="positions">0</div><div class="note" id="position-note">open</div></div>
          <div class="metric"><div class="label">Raw Signals</div><div class="value" id="raw-signals">0 / 0</div><div class="note">long / short</div></div>
          <div class="metric"><div class="label">Live Orders</div><div class="value" id="orders">0</div><div class="note" id="orders-note">submitted</div></div>
        </div>

        <section class="panel">
          <div class="panel-head">
            <div class="panel-title">Symbol Board</div>
            <div class="muted" id="symbol-count">0 symbols</div>
          </div>
          <div class="panel-body">
            <table>
              <thead>
                <tr>
                  <th style="width: 102px;">Symbol</th>
                  <th style="width: 92px;">State</th>
                  <th style="width: 86px;">Price</th>
                  <th style="width: 74px;">Ret10</th>
                  <th style="width: 74px;">OI</th>
                  <th style="width: 72px;">Taker</th>
                  <th style="width: 68px;">Score</th>
                  <th style="width: 90px;">Type</th>
                  <th style="width: 96px;">Spark</th>
                  <th>Reason</th>
                </tr>
              </thead>
              <tbody id="symbols-body"></tbody>
            </table>
          </div>
        </section>

        <section class="panel">
          <div class="panel-head">
            <div class="panel-title">Live Orders</div>
            <div class="muted" id="order-count">0</div>
          </div>
          <div class="panel-body">
            <table>
              <thead>
                <tr>
                  <th style="width: 82px;">Time</th>
                  <th style="width: 100px;">Symbol</th>
                  <th style="width: 98px;">Side</th>
                  <th style="width: 96px;">Qty</th>
                  <th style="width: 96px;">Price</th>
                  <th>Status</th>
                </tr>
              </thead>
              <tbody id="orders-body"></tbody>
            </table>
          </div>
        </section>
      </section>

      <aside class="right">
        <section class="panel">
          <div class="panel-head">
            <div class="panel-title">Signal Mix</div>
            <div class="muted" id="decision-count">0 decisions</div>
          </div>
          <div class="bars" id="mix-bars"></div>
        </section>

        <section class="panel">
          <div class="panel-head">
            <div class="panel-title">Reject Pressure</div>
            <div class="muted">top reasons</div>
          </div>
          <div class="bars" id="reject-bars"></div>
        </section>

        <section class="panel">
          <div class="panel-head">
            <div class="panel-title">Event Stream</div>
            <div class="muted" id="event-count">0</div>
          </div>
          <div class="event-list" id="events"></div>
        </section>
      </aside>
    </main>
  </div>

  <script>
    const REFRESH_MS = {refresh_ms};
    const fmt = new Intl.NumberFormat(undefined, {{ maximumFractionDigits: 4 }});
    const money = new Intl.NumberFormat(undefined, {{ maximumFractionDigits: 2 }});

    function clsNum(value) {{
      if (value > 0) return 'num pos';
      if (value < 0) return 'num neg';
      return 'num flat';
    }}

    function pct(value, digits = 2) {{
      if (value === null || value === undefined || Number.isNaN(Number(value))) return 'n/a';
      return (Number(value) * 100).toFixed(digits) + '%';
    }}

    function actionLabel(row) {{
      const raw = row.raw_action || '';
      const finalAction = row.final_action || '';
      if (row.live_state === 'placed') return ['Placed', 'placed'];
      if (finalAction.startsWith('OPEN')) return [finalAction.replace('OPEN_', ''), 'open'];
      if (raw.startsWith('OPEN')) return [raw.replace('OPEN_', '') + ' gated', 'rejected'];
      return ['Hold', ''];
    }}

    function escapeHtml(value) {{
      return String(value ?? '').replace(/[&<>"']/g, ch => ({{
        '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
      }}[ch]));
    }}

    function sparkline(points, up) {{
      if (!points || points.length < 2) return '<svg class="spark"></svg>';
      const w = 82, h = 26, pad = 2;
      const prices = points.map(p => Number(p.p)).filter(Number.isFinite);
      const min = Math.min(...prices), max = Math.max(...prices);
      const span = Math.max(1e-12, max - min);
      const d = points.map((p, i) => {{
        const x = pad + i * ((w - pad * 2) / Math.max(1, points.length - 1));
        const y = h - pad - ((Number(p.p) - min) / span) * (h - pad * 2);
        return `${{i === 0 ? 'M' : 'L'}} ${{x.toFixed(1)}} ${{y.toFixed(1)}}`;
      }}).join(' ');
      const color = up ? 'var(--green)' : 'var(--red)';
      return `<svg class="spark" viewBox="0 0 ${{w}} ${{h}}" aria-hidden="true"><path d="${{d}}" fill="none" stroke="${{color}}" stroke-width="1.7" stroke-linecap="round"/></svg>`;
    }}

    function barRows(container, rows, color) {{
      if (!rows || rows.length === 0) {{
        container.innerHTML = '<div class="empty">No data</div>';
        return;
      }}
      const max = Math.max(...rows.map(r => r[1]), 1);
      container.innerHTML = rows.map(r => `
        <div class="bar-row">
          <div class="bar-label" title="${{escapeHtml(r[0])}}">${{escapeHtml(r[0])}}</div>
          <div class="bar-track"><div class="bar-fill" style="width:${{Math.max(3, r[1] / max * 100)}}%; background:${{color}}"></div></div>
          <div class="muted">${{r[1]}}</div>
        </div>
      `).join('');
    }}

    async function loadState() {{
      const response = await fetch('/api/state', {{ cache: 'no-store' }});
      if (!response.ok) throw new Error('state ' + response.status);
      return response.json();
    }}

    function render(state) {{
      document.getElementById('refresh-time').textContent = 'updated ' + state.generated_at_text;
      document.getElementById('log-path').textContent = state.log.path || 'log';

      const account = state.account || {{}};
      const data = account.data || null;
      const guard = account.guard || null;
      document.getElementById('wallet').textContent = data ? money.format(data.total_wallet_balance) : 'n/a';
      document.getElementById('available').textContent = data ? money.format(data.available_balance) : 'n/a';
      document.getElementById('positions').textContent = data ? String((data.open_positions || []).length) : '0';
      document.getElementById('position-note').textContent = account.error ? account.error : 'open';
      document.getElementById('wallet-note').textContent = data && data.multi_assets_margin ? 'multi-assets' : 'USDT-M';

      const guardPill = document.getElementById('guard-pill');
      guardPill.textContent = guard ? (guard.allowed ? 'guard pass' : 'guard blocked') : 'guard n/a';
      guardPill.className = 'pill ' + (guard && guard.allowed ? 'good' : 'bad');
      const freshPill = document.getElementById('fresh-pill');
      freshPill.textContent = state.log.exists ? (state.log.fresh ? 'log fresh' : 'log stale') : 'log missing';
      freshPill.className = 'pill ' + (state.log.exists ? (state.log.fresh ? 'good' : 'warn') : 'bad');
      const killPill = document.getElementById('kill-pill');
      killPill.textContent = account.kill_switch_active ? 'kill active' : 'kill clear';
      killPill.className = 'pill ' + (account.kill_switch_active ? 'bad' : 'good');

      const raw = state.summary.raw_actions || {{}};
      const longCount = Number(raw.OPEN_LONG || 0);
      const shortCount = Number(raw.OPEN_SHORT || 0);
      document.getElementById('raw-signals').textContent = `${{longCount}} / ${{shortCount}}`;
      const orders = state.summary.orders || {{}};
      document.getElementById('orders').textContent = String(orders.placed || 0);
      document.getElementById('orders-note').textContent = `${{orders.dry_run || 0}} dry, ${{orders.live_blocked || 0}} blocked`;

      const symbols = state.symbols || [];
      document.getElementById('symbol-count').textContent = symbols.length + ' symbols';
      const symbolBody = document.getElementById('symbols-body');
      symbolBody.innerHTML = symbols.length ? symbols.map(row => {{
        const [label, klass] = actionLabel(row);
        const sideClass = row.raw_action.includes('SHORT') ? 'short' : row.raw_action.includes('LONG') ? 'long' : '';
        return `<tr>
          <td><span class="symbol">${{escapeHtml(row.symbol)}}</span><div class="muted">${{escapeHtml(row.time)}}</div></td>
          <td><span class="state ${{klass}}"><span class="side ${{sideClass}}">${{escapeHtml(label)}}</span></span></td>
          <td>${{fmt.format(row.price || 0)}}</td>
          <td class="${{clsNum(row.return_10)}}">${{pct(row.return_10)}}</td>
          <td class="${{clsNum(row.oi_change || 0)}}">${{row.oi_change === null ? 'n/a' : pct(row.oi_change)}}</td>
          <td class="${{clsNum((row.taker || 1) - 1)}}">${{row.taker === null ? 'n/a' : Number(row.taker).toFixed(2)}}</td>
          <td>${{row.score ? Number(row.score).toFixed(1) : '0.0'}}</td>
          <td title="${{escapeHtml(row.coin_type)}}">${{escapeHtml(row.coin_type || row.regime || '')}}</td>
          <td>${{sparkline(row.spark, row.return_10 >= 0)}}</td>
          <td class="reason" title="${{escapeHtml(row.reason)}}">${{escapeHtml(row.reason)}}</td>
        </tr>`;
      }}).join('') : '<tr><td colspan="10"><div class="empty">No decisions loaded</div></td></tr>';

      const orderBody = document.getElementById('orders-body');
      const orderRows = state.orders || [];
      document.getElementById('order-count').textContent = String(orderRows.length);
      orderBody.innerHTML = orderRows.length ? orderRows.map(row => `
        <tr>
          <td>${{escapeHtml(row.time)}}</td>
          <td><span class="symbol">${{escapeHtml(row.symbol)}}</span></td>
          <td>${{escapeHtml(row.action)}}</td>
          <td>${{fmt.format(row.quantity || 0)}}</td>
          <td>${{fmt.format(row.price || 0)}}</td>
          <td>${{escapeHtml(row.status || row.reason)}}</td>
        </tr>
      `).join('') : '<tr><td colspan="6"><div class="empty">No live orders</div></td></tr>';

      document.getElementById('decision-count').textContent = state.summary.decisions_loaded + ' decisions';
      const mixRows = Object.entries(raw).sort((a, b) => b[1] - a[1]).slice(0, 8);
      barRows(document.getElementById('mix-bars'), mixRows, 'var(--cyan)');
      barRows(document.getElementById('reject-bars'), state.summary.top_reject_reasons || [], 'var(--amber)');

      const events = (state.events || []).slice(-36).reverse();
      document.getElementById('event-count').textContent = String(events.length);
      document.getElementById('events').innerHTML = events.length ? events.map(row => {{
        const [label, klass] = actionLabel(row);
        return `<div class="event">
          <div class="time">${{escapeHtml(row.time)}}</div>
          <div><span class="symbol">${{escapeHtml(row.symbol)}}</span></div>
          <div class="event-score"><span class="state ${{klass}}">${{escapeHtml(label)}}</span></div>
          <div class="reason" title="${{escapeHtml(row.reason)}}">${{escapeHtml(row.reason)}}</div>
        </div>`;
      }}).join('') : '<div class="empty">No events</div>';
    }}

    async function tick() {{
      try {{
        render(await loadState());
      }} catch (error) {{
        document.getElementById('refresh-time').innerHTML = '<span class="error">' + escapeHtml(error.message) + '</span>';
      }}
    }}

    tick();
    setInterval(tick, REFRESH_MS);
  </script>
</body>
</html>"""

