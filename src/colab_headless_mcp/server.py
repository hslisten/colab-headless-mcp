"""JSON-RPC 2.0 stdio Model Context Protocol (MCP) server."""

from __future__ import annotations

import concurrent.futures
import json
import sys
import threading
from typing import Any, TextIO

from colab_headless_mcp import __version__
from colab_headless_mcp.config import (
    PROTOCOL_VERSION,
    SERVER_NAME,
    RequestCancelledError,
    bind_call_context,
    load_instructions,
    redact_secrets,
)
from colab_headless_mcp.tools import ColabService


class McpStdioServer:
    """Line-delimited JSON-RPC 2.0 stdio MCP server exposing `ColabService` tools."""

    def __init__(
        self,
        service: ColabService | None = None,
        *,
        stdin: TextIO | None = None,
        stdout: TextIO | None = None,
        stderr: TextIO | None = None,
        max_workers: int = 8,
    ) -> None:
        self._service = ColabService() if service is None else service
        self._tools = self._service.tool_registry()
        self._stdin = sys.stdin if stdin is None else stdin
        self._stdout = sys.stdout if stdout is None else stdout
        self._stderr = sys.stderr if stderr is None else stderr
        self._max_workers = max(1, int(max_workers))
        self._write_lock = threading.Lock()
        self._inflight_lock = threading.Lock()
        self._inflight: dict[Any, threading.Event] = {}

    def _send(self, payload: dict[str, Any]) -> None:
        encoded = json.dumps(payload, ensure_ascii=False) + "\n"
        with self._write_lock:
            self._stdout.write(encoded)
            self._stdout.flush()

    def handle_message(self, message: dict[str, Any]) -> dict[str, Any] | None:
        """Process a single parsed JSON-RPC 2.0 request and return a response or None."""
        method = message.get("method")
        msg_id = message.get("id")

        if method == "initialize":
            params = message.get("params") or {}
            result: dict[str, Any] = {
                "protocolVersion": params.get("protocolVersion") or PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": SERVER_NAME, "version": __version__},
            }
            instructions = load_instructions(self._service.settings.instructions_file)
            if instructions:
                result["instructions"] = instructions
            return {"jsonrpc": "2.0", "id": msg_id, "result": result}

        if method == "notifications/initialized":
            return None

        if method == "notifications/cancelled":
            params = message.get("params") or {}
            req_id = params.get("requestId")
            with self._inflight_lock:
                cancel_ev = self._inflight.get(req_id)
            if cancel_ev is not None:
                cancel_ev.set()
            return None

        if method == "ping":
            return {"jsonrpc": "2.0", "id": msg_id, "result": {}}

        if method == "tools/list":
            tool_defs = [
                {
                    "name": name,
                    "title": meta["title"],
                    "description": meta["description"],
                    "inputSchema": meta["inputSchema"],
                }
                for name, meta in self._tools.items()
            ]
            return {"jsonrpc": "2.0", "id": msg_id, "result": {"tools": tool_defs}}

        if method == "tools/call":
            params = message.get("params") or {}
            tool_name = str(params.get("name", ""))
            tool_meta = self._tools.get(tool_name)
            if tool_meta is None and tool_name.startswith("colab_"):
                tool_meta = self._tools.get(tool_name[len("colab_") :])
            if tool_meta is None:
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": {
                        "content": [{"type": "text", "text": f"Unknown tool: {tool_name}"}],
                        "isError": True,
                    },
                }
            progress_token = (params.get("_meta") or {}).get("progressToken")
            cancel_event = threading.Event()
            if msg_id is not None:
                with self._inflight_lock:
                    self._inflight[msg_id] = cancel_event

            progress_cb = None
            if progress_token is not None:

                def _emit_progress(progress: float, total: float | None, message_text: str) -> None:
                    prog_params: dict[str, Any] = {
                        "progressToken": progress_token,
                        "progress": progress,
                        "message": message_text,
                    }
                    if total is not None:
                        prog_params["total"] = total
                    self._send(
                        {
                            "jsonrpc": "2.0",
                            "method": "notifications/progress",
                            "params": prog_params,
                        }
                    )

                progress_cb = _emit_progress

            try:
                with bind_call_context(progress_cb=progress_cb, cancel_event=cancel_event):
                    out = tool_meta["handler"](params.get("arguments") or {})
                text_out = (
                    out if isinstance(out, str) else json.dumps(out, indent=2, ensure_ascii=False)
                )
                result_obj: dict[str, Any] = {"content": [{"type": "text", "text": text_out}]}
                if isinstance(out, dict):
                    result_obj["structuredContent"] = out
                return {"jsonrpc": "2.0", "id": msg_id, "result": result_obj}
            except RequestCancelledError as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": {
                        "content": [{"type": "text", "text": f"Cancelled: {exc}"}],
                        "isError": True,
                    },
                }
            except Exception as exc:
                safe_error = redact_secrets(f"{type(exc).__name__}: {exc}")
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": {
                        "content": [{"type": "text", "text": safe_error}],
                        "isError": True,
                    },
                }
            finally:
                if msg_id is not None:
                    with self._inflight_lock:
                        self._inflight.pop(msg_id, None)

        if msg_id is not None:
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "error": {"code": -32601, "message": f"Unsupported method: {method}"},
            }
        return None

    def _dispatch_message(self, message: dict[str, Any]) -> None:
        response = self.handle_message(message)
        if response is not None:
            self._send(response)

    def serve_forever(self) -> None:
        self._stderr.write(f"{SERVER_NAME} {__version__} stdio MCP server ready\n")
        self._stderr.flush()

        try:
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=self._max_workers,
                thread_name_prefix="colab-mcp",
            ) as executor:
                pending: list[concurrent.futures.Future[None]] = []
                for raw_line in self._stdin:
                    line = raw_line.strip()
                    if not line:
                        continue
                    try:
                        parsed = json.loads(line)
                    except json.JSONDecodeError as exc:
                        self._send(
                            {
                                "jsonrpc": "2.0",
                                "id": None,
                                "error": {
                                    "code": -32700,
                                    "message": f"Parse error: {exc.msg}",
                                },
                            }
                        )
                        continue
                    if not isinstance(parsed, dict):
                        self._send(
                            {
                                "jsonrpc": "2.0",
                                "id": None,
                                "error": {
                                    "code": -32600,
                                    "message": "Invalid Request: expected object",
                                },
                            }
                        )
                        continue
                    if parsed.get("method") == "tools/call":
                        pending = [f for f in pending if not f.done()]
                        pending.append(executor.submit(self._dispatch_message, parsed))
                    else:
                        self._dispatch_message(parsed)

                for fut in pending:
                    fut.result()
        finally:
            self._service.close()
