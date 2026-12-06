"""JSON-RPC 2.0 stdio Model Context Protocol (MCP) server."""

from __future__ import annotations

import json
import sys
from typing import Any, TextIO

from colab_headless_mcp import __version__
from colab_headless_mcp.config import PROTOCOL_VERSION, SERVER_NAME, redact_secrets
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
    ) -> None:
        self._service = ColabService() if service is None else service
        self._tools = self._service.tool_registry()
        self._stdin = sys.stdin if stdin is None else stdin
        self._stdout = sys.stdout if stdout is None else stdout
        self._stderr = sys.stderr if stderr is None else stderr

    def _send(self, payload: dict[str, Any]) -> None:
        self._stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self._stdout.flush()

    def handle_message(self, message: dict[str, Any]) -> dict[str, Any] | None:
        """Process a single parsed JSON-RPC 2.0 request and return a response or None."""
        method = message.get("method")
        msg_id = message.get("id")

        if method == "initialize":
            params = message.get("params") or {}
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "protocolVersion": params.get("protocolVersion") or PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": SERVER_NAME, "version": __version__},
                },
            }

        if method == "notifications/initialized":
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
            if tool_meta is None:
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": {
                        "content": [{"type": "text", "text": f"Unknown tool: {tool_name}"}],
                        "isError": True,
                    },
                }
            try:
                out = tool_meta["handler"](params.get("arguments") or {})
                text_out = (
                    out if isinstance(out, str) else json.dumps(out, indent=2, ensure_ascii=False)
                )
                result_obj: dict[str, Any] = {"content": [{"type": "text", "text": text_out}]}
                if isinstance(out, dict):
                    result_obj["structuredContent"] = out
                return {"jsonrpc": "2.0", "id": msg_id, "result": result_obj}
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

        if msg_id is not None:
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "error": {"code": -32601, "message": f"Unsupported method: {method}"},
            }
        return None

    def serve_forever(self) -> None:
        self._stderr.write(f"{SERVER_NAME} {__version__} stdio MCP server ready\n")
        self._stderr.flush()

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
                        "error": {"code": -32700, "message": f"Parse error: {exc.msg}"},
                    }
                )
                continue
            if not isinstance(parsed, dict):
                self._send(
                    {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {"code": -32600, "message": "Invalid Request: expected object"},
                    }
                )
                continue
            response = self.handle_message(parsed)
            if response is not None:
                self._send(response)
