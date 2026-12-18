"""HTTP/1.1 server implementing POST /act and POST /callback per competition spec."""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from .cards import sort_cards_asc
from .nn_eval import PurePythonQNet, load_qnet
from .strategy import PASS_RESPONSE, choose_action
from .tracker import TrackerRegistry


def _is_danks_model_path(model_path: str | None) -> bool:
    if not model_path:
        return False
    low = model_path.lower()
    return low.startswith("danks:") or low.endswith(".pt") or low.endswith(".pth")


class BotContext:
    """Per-process bot state (never shared across the two OS instance processes)."""

    def __init__(
        self,
        instance_name: str = "instance",
        time_budget_sec: float = 1.05,
        enable_pimc: bool = True,
        model_path: str | None = None,
        disable_nn: bool = False,
    ) -> None:
        self.instance_name = instance_name
        self.time_budget_sec = time_budget_sec
        self.enable_pimc = enable_pimc
        self.registry = TrackerRegistry()
        self.lock = threading.Lock()
        self.logger = logging.getLogger(f"guandan_ai.{instance_name}")
        self.danks_agent = None
        if not disable_nn and _is_danks_model_path(model_path):
            from .danks_adapter import DanKSPolicyAgent

            self.danks_agent = DanKSPolicyAgent(model_path)  # type: ignore[arg-type]
            self.qnet = None
        else:
            self.qnet: PurePythonQNet | None = None if disable_nn else load_qnet(model_path)


def make_handler(bot_ctx: BotContext) -> type[BaseHTTPRequestHandler]:
    """Create a request handler class bound to a dedicated BotContext."""

    class CompetitionHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            # Suppress noisy default stderr HTTP access logs; use structured logger instead
            pass

        def _send_json(self, status_code: int, obj: dict) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
            self.close_connection = True

        def _read_json(self) -> dict:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            if self.path.rstrip("/") == "/health":
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "instance": bot_ctx.instance_name,
                        "model_loaded": (bot_ctx.danks_agent is not None or bot_ctx.qnet is not None),
                        "model_name": (
                            bot_ctx.danks_agent.model_name
                            if bot_ctx.danks_agent is not None
                            else (bot_ctx.qnet.model_name if bot_ctx.qnet else None)
                        ),
                    },
                )
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0].rstrip("/")
            if path == "/callback":
                try:
                    data = self._read_json()
                except Exception:
                    data = {}
                self._send_json(200, {"received": True})
                if data and not data.get("success", True):
                    bot_ctx.logger.warning(
                        "[%s] CALLBACK FAIL round=%s stage=%s game=%s seq=%s seat=%s reason=%s msg=%s",
                        bot_ctx.instance_name,
                        data.get("round"),
                        data.get("stage"),
                        data.get("game_no"),
                        data.get("seq"),
                        data.get("seat"),
                        data.get("reason"),
                        data.get("message"),
                    )
                return

            if path == "/act":
                t0 = time.perf_counter()
                req: dict = {}
                try:
                    req = self._read_json()
                    with bot_ctx.lock:
                        if bot_ctx.danks_agent is not None:
                            resp = bot_ctx.danks_agent.act(req)
                        else:
                            state = bot_ctx.registry.get_or_create(req)
                            ctx = state.update(req)
                            resp = choose_action(
                                req,
                                state,
                                ctx,
                                time_budget_sec=bot_ctx.time_budget_sec,
                                enable_pimc=bot_ctx.enable_pimc,
                                qnet=bot_ctx.qnet,
                            )
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    bot_ctx.logger.info(
                        "[%s] ACT r=%s st=%s g=%s seq=%s action=%s (%.1fms)",
                        bot_ctx.instance_name,
                        req.get("round"),
                        req.get("stage"),
                        req.get("game_no"),
                        req.get("seq"),
                        resp.get("action"),
                        elapsed_ms,
                    )
                    self._send_json(200, resp)
                except Exception as exc:
                    bot_ctx.logger.exception(
                        "[%s] ERROR in /act, triggering safe fallback: %s",
                        bot_ctx.instance_name,
                        exc,
                    )
                    fallback = _emergency_fallback(req)
                    self._send_json(200, fallback)
                return

            self._send_json(404, {"error": "not found"})

    return CompetitionHandler


def _emergency_fallback(req: dict) -> dict:
    """Last-resort legal response to avoid HTTP_ERROR or LEADING_PASS."""
    trick = req.get("current_trick", [])
    has_play = any(e.get("action") == "play" for e in trick)
    hand = req.get("hand", [])
    if not has_play and hand:
        return {"action": "play", "cards": [sort_cards_asc(hand)[0]]}
    return PASS_RESPONSE


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def run_server(
    host: str = "0.0.0.0",
    port: int = 8001,
    instance_name: str = "instance-A",
    time_budget_sec: float = 1.05,
    enable_pimc: bool = True,
    log_file: str | None = None,
    model_path: str | None = None,
    disable_nn: bool = False,
) -> None:
    """Start blocking HTTP/1.1 bot server."""
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if log_file:
        os.makedirs(os.path.dirname(os.path.abspath(log_file)), exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=handlers,
        force=True,
    )
    bot_ctx = BotContext(
        instance_name=instance_name,
        time_budget_sec=time_budget_sec,
        enable_pimc=enable_pimc,
        model_path=model_path,
        disable_nn=disable_nn,
    )
    server = ReusableThreadingHTTPServer((host, port), make_handler(bot_ctx))
    bot_ctx.logger.info(
        "Guandan AI [%s] listening on http://%s:%d (pid=%d, pimc=%s, budget=%.2fs, model=%s)",
        instance_name,
        host,
        port,
        os.getpid(),
        enable_pimc,
        time_budget_sec,
        bot_ctx.danks_agent.model_name
        if bot_ctx.danks_agent is not None
        else (bot_ctx.qnet.model_name if bot_ctx.qnet else "heuristic"),
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        bot_ctx.logger.info("Shutting down [%s]", instance_name)
    finally:
        server.server_close()
