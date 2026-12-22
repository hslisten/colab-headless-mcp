"""Tests for Streamable HTTP/SSE parsing, 401 refresh retry, and session recovery."""

from __future__ import annotations

import http.client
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
        return (
            200,
            {"mcp-session-id": "fresh-sid"},
            json.dumps({"jsonrpc": "2.0", "result": {"content": [{"type": "text", "text": "ok"}]}}),
        )

    monkeypatch.setattr(client, "_raw_post", fake_raw_post)
    res = client.call_tool("list_runtimes")
    assert res["text"] == "ok"
    assert methods == ["tools/call", "initialize", "notifications/initialized", "tools/call"]
    assert client._session_id == "fresh-sid"


def test_raw_post_recovers_complete_sse_from_incomplete_read_and_raises_on_truncated(monkeypatch):
    tokens = DummyTokens()
    client = ColabUpstreamClient(tokens, endpoint="https://example.invalid/mcp")

    class IncompleteResp:
        status = 200

        def __init__(self, partial: bytes) -> None:
            self.headers = {"Mcp-Session-Id": "sid-inc"}
            self._partial = partial

        def read(self) -> bytes:
            raise http.client.IncompleteRead(self._partial, 100)

        def __enter__(self) -> IncompleteResp:
            return self

        def __exit__(self, *_exc: object) -> None:
            return None

    complete_sse = b'data: {"jsonrpc":"2.0","id":"1","result":{"ok":true}}\n'
    monkeypatch.setattr(
        "urllib.request.urlopen", lambda req, timeout=660: IncompleteResp(complete_sse)
    )
    status, headers, text = client._raw_post({"jsonrpc": "2.0", "method": "ping"})
    assert status == 200
    assert headers["mcp-session-id"] == "sid-inc"
    assert ColabUpstreamClient.parse_mcp_body(text) == {
        "jsonrpc": "2.0",
        "id": "1",
        "result": {"ok": True},
    }

    truncated = b'data: {"jsonrpc":"2.0","id":"1","res'
    monkeypatch.setattr(
        "urllib.request.urlopen", lambda req, timeout=660: IncompleteResp(truncated)
    )
    with pytest.raises(RuntimeError, match="IncompleteRead"):
        client._raw_post({"jsonrpc": "2.0", "method": "ping"})


def test_ensure_initialized_is_thread_safe_and_initializes_once(monkeypatch):
    import threading
    import time

    tokens = DummyTokens()
    client = ColabUpstreamClient(tokens, endpoint="https://example.invalid/mcp")
    init_calls = 0

    def fake_raw_post(payload: dict[str, Any], timeout_s: int = 660):
        nonlocal init_calls
        if payload["method"] == "initialize":
            init_calls += 1
            time.sleep(0.05)
            return (
                200,
                {"mcp-session-id": "shared-sid"},
                json.dumps({"jsonrpc": "2.0", "result": {}}),
            )
        return 202, {}, ""

    monkeypatch.setattr(client, "_raw_post", fake_raw_post)
    threads = [threading.Thread(target=client.ensure_initialized) for _ in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)

    assert init_calls == 1
    assert client._session_id == "shared-sid"


def test_connection_info_cache_refresh_and_invalidation(monkeypatch):
    tokens = DummyTokens()
    client = ColabUpstreamClient(tokens, endpoint="https://example.invalid/mcp")
    get_rt_calls = 0

    def fake_call_tool(name: str, arguments=None, *, timeout_s=660, _retry_delay_s=0.5):
        nonlocal get_rt_calls
        assert name == "get_runtime"
        get_rt_calls += 1
        return {
            "text": "",
            "structured": {
                "connectionInfo": {
                    "url": "https://rt.colab.dev",
                    "token": f"proxy_tok_{get_rt_calls}",
                    "expireTime": "2099-01-01T00:00:00Z",
                }
            },
            "is_error": False,
        }

    monkeypatch.setattr(client, "call_tool", fake_call_tool)
    first = client.get_connection_info("runtimes/r1")
    second = client.get_connection_info("runtimes/r1")
    assert first["token"] == "proxy_tok_1"
    assert second["token"] == "proxy_tok_1"
    assert get_rt_calls == 1

    forced = client.get_connection_info("runtimes/r1", force_refresh=True)
    assert forced["token"] == "proxy_tok_2"
    assert get_rt_calls == 2

    client.invalidate_connection_info("runtimes/r1")
    after_inv = client.get_connection_info("runtimes/r1")
    assert after_inv["token"] == "proxy_tok_3"
    assert get_rt_calls == 3


def test_call_tool_retries_idempotent_reads_once_on_timeout_not_mutations(monkeypatch):
    tokens = DummyTokens()
    client = ColabUpstreamClient(tokens, endpoint="https://example.invalid/mcp")
    client._session_id = "sid-1"
    attempts = 0

    def flaky_rpc(method, params=None, *, notify=False, timeout_s=660, **_kw):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise TimeoutError("The read operation timed out")
        return {"result": {"content": [{"type": "text", "text": "ok"}]}}

    monkeypatch.setattr(client, "rpc", flaky_rpc)
    res = client.call_tool("get_runtime", {"name": "runtimes/r1"}, _retry_delay_s=0.0)
    assert res["text"] == "ok"
    assert attempts == 2

    # Non-idempotent mutation must NOT auto-retry on TimeoutError.
    attempts = 0
    with pytest.raises(TimeoutError):
        client.call_tool("create_runtime", {}, _retry_delay_s=0.0)
    assert attempts == 1


def test_call_tool_delete_runtime_retries_and_treats_404_as_idempotent(monkeypatch):
    tokens = DummyTokens()
    client = ColabUpstreamClient(tokens, endpoint="https://example.invalid/mcp")
    client._session_id = "sid-1"
    client._conn_cache["runtimes/r1"] = (9e12, {"url": "https://rt", "token": "t"})

    attempts = 0

    def flaky_delete(method, params=None, *, notify=False, timeout_s=660, **_kw):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("Colab MCP HTTP 503: Service Unavailable")
        if attempts == 2:
            raise TimeoutError("Read timed out")
        return {"result": {"content": [{"type": "text", "text": "deleted"}]}}

    monkeypatch.setattr(client, "rpc", flaky_delete)
    res = client.call_tool("delete_runtime", {"name": "runtimes/r1"}, _retry_delay_s=0.0)
    assert res["is_error"] is False
    assert attempts == 3
    assert "runtimes/r1" not in client._conn_cache

    # 404 / NOT_FOUND (raised or isError payload) is treated as already deleted.
    def not_found_exc(method, params=None, *, notify=False, timeout_s=660, **_kw):
        raise RuntimeError("Colab MCP HTTP 404: NOT_FOUND")

    monkeypatch.setattr(client, "rpc", not_found_exc)
    res404 = client.call_tool("delete_runtime", {"name": "runtimes/gone"}, _retry_delay_s=0.0)
    assert res404["is_error"] is False
    assert res404["structured"] == {"already_deleted": True}

    def not_found_payload(method, params=None, *, notify=False, timeout_s=660, **_kw):
        return {
            "result": {
                "content": [{"type": "text", "text": "Runtime does not exist"}],
                "isError": True,
            }
        }

    monkeypatch.setattr(client, "rpc", not_found_payload)
    res_gone = client.call_tool("delete_runtime", {"name": "runtimes/gone"}, _retry_delay_s=0.0)
    assert res_gone["is_error"] is False
    assert res_gone["structured"] == {"already_deleted": True}
