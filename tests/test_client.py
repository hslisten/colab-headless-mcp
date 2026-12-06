"""Tests for Streamable HTTP/SSE parsing, 401 refresh retry, and session recovery."""

from __future__ import annotations

import json
from typing import Any

import pytest

from colab_headless_mcp.client import ColabUpstreamClient


class DummyTokens:
    def __init__(self) -> None:
        self.version = 1
        self.invalidated = 0

    def get_auth(self) -> tuple[str, str]:
        return f"ya29.tok_v{self.version}", "demo-project"

    def invalidate(self) -> None:
        self.invalidated += 1
        self.version += 1


def test_parse_mcp_body_handles_json_and_sse():
    plain = ColabUpstreamClient.parse_mcp_body('{"jsonrpc":"2.0","id":"1","result":{"ok":true}}')
    assert plain == {"jsonrpc": "2.0", "id": "1", "result": {"ok": True}}

    sse = (
        "event: message\n"
        'data: {"jsonrpc":"2.0","method":"notifications/progress"}\n\n'
        "event: message\n"
        'data: {"jsonrpc":"2.0","id":"2","result":{"content":[{"type":"text","text":"hi"}]}}\n'
        "data: [DONE]\n"
    )
    parsed = ColabUpstreamClient.parse_mcp_body(sse)
    assert parsed is not None
    assert parsed["id"] == "2"

    with pytest.raises(RuntimeError, match="boom"):
        ColabUpstreamClient.parse_mcp_body(
            'data: {"jsonrpc":"2.0","id":"3","error":{"message":"boom"}}\n'
        )


def test_rpc_retries_once_on_401_and_refreshes_token(monkeypatch):
    tokens = DummyTokens()
    client = ColabUpstreamClient(tokens, endpoint="https://example.invalid/mcp")
    seen_tokens: list[str] = []

    def fake_raw_post(payload: dict[str, Any], timeout_s: int = 660):
        tok, _ = tokens.get_auth()
        seen_tokens.append(tok)
        if len(seen_tokens) == 1:
            return 401, {}, "Unauthorized"
        return 200, {"mcp-session-id": "sid-1"}, json.dumps({"jsonrpc": "2.0", "result": {"v": 2}})

    monkeypatch.setattr(client, "_raw_post", fake_raw_post)
    resp = client.rpc("tools/call", {"name": "list_runtimes"})
    assert resp == {"jsonrpc": "2.0", "result": {"v": 2}}
    assert tokens.invalidated == 1
    assert seen_tokens == ["ya29.tok_v1", "ya29.tok_v2"]


def test_rpc_recovers_expired_mcp_session_on_404(monkeypatch):
    tokens = DummyTokens()
    client = ColabUpstreamClient(tokens, endpoint="https://example.invalid/mcp")
    client._session_id = "stale-sid"
    methods: list[str] = []

    def fake_raw_post(payload: dict[str, Any], timeout_s: int = 660):
        method = payload["method"]
        methods.append(method)
        if method == "tools/call" and len(methods) == 1:
            return 404, {}, "session expired"
        if method == "initialize":
            return (
                200,
                {"mcp-session-id": "fresh-sid"},
                json.dumps({"jsonrpc": "2.0", "result": {}}),
            )
        if method == "notifications/initialized":
            return 202, {}, ""
        return 200, {"mcp-session-id": "fresh-sid"}, json.dumps(
            {"jsonrpc": "2.0", "result": {"content": [{"type": "text", "text": "ok"}]}}
        )

    monkeypatch.setattr(client, "_raw_post", fake_raw_post)
    res = client.call_tool("list_runtimes")
    assert res["text"] == "ok"
    assert methods == ["tools/call", "initialize", "notifications/initialized", "tools/call"]
    assert client._session_id == "fresh-sid"
