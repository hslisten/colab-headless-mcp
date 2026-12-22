"""Streamable HTTP / SSE MCP client for Google's headless Colab MCP endpoint."""

from __future__ import annotations

import contextlib
import http.client
import json
import random
import threading
import time
import urllib.error
import urllib.request
import uuid
from typing import Any

from colab_headless_mcp import __version__
from colab_headless_mcp.auth import TokenManager
from colab_headless_mcp.config import (
    DEFAULT_ENDPOINT,
    PROTOCOL_VERSION,
    SERVER_NAME,
    parse_rfc3339_utc,
    redact_secrets,
)

_IDEMPOTENT_READ_TOOLS: frozenset[str] = frozenset(
    {"get_runtime", "list_runtimes", "get_subscription", "list_runtime_specs"}
)
_IDEMPOTENT_DELETE_TOOLS: frozenset[str] = frozenset({"delete_runtime"})
_TRANSIENT_MARKERS: tuple[str, ...] = (
    "http 429",
    "http 502",
    "http 503",
    "http 504",
    "incompleteread",
    "timed out",
    "timeout",
)
_NOT_FOUND_MARKERS: tuple[str, ...] = (
    "http 404",
    "not_found",
    "not found",
    "does not exist",
)
_CONN_CACHE_MAX_TTL_S = 300.0
_CONN_EXPIRY_MARGIN_S = 120.0


def _is_not_found_error(text: str) -> bool:
    lowered = text.lower()
    return any(marker in lowered for marker in _NOT_FOUND_MARKERS)


def _parse_iso_epoch(raw: str) -> float | None:
    parsed = parse_rfc3339_utc(raw)
    return None if parsed is None else parsed.timestamp()


class ColabUpstreamClient:
    """JSON-RPC 2.0 Streamable HTTP client with automatic 401 and session recovery."""

    def __init__(self, tokens: TokenManager, endpoint: str = DEFAULT_ENDPOINT) -> None:
        self._tokens = tokens
        self._endpoint = endpoint
        self._session_id: str | None = None
        self._session_lock = threading.RLock()
        self._conn_lock = threading.Lock()
        self._conn_cache: dict[str, tuple[float, dict[str, str]]] = {}

    def _raw_post(
        self,
        payload: dict[str, Any],
        timeout_s: int = 660,
    ) -> tuple[int, dict[str, str], str]:
        token, quota_project = self._tokens.get_auth()
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "Mcp-Protocol-Version": PROTOCOL_VERSION,
            "Authorization": f"Bearer {token}",
        }
        if quota_project:
            headers["X-Goog-User-Project"] = quota_project
        with self._session_lock:
            session_id = self._session_id
        if session_id:
            headers["Mcp-Session-Id"] = session_id

        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(self._endpoint, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                resp_headers = {k.lower(): v for k, v in resp.headers.items()}
                try:
                    raw = resp.read()
                except http.client.IncompleteRead as exc:
                    partial_text = exc.partial.decode("utf-8", errors="replace")
                    parsed = None
                    with contextlib.suppress(Exception):
                        parsed = self.parse_mcp_body(partial_text)
                    if parsed is not None:
                        return resp.status, resp_headers, partial_text
                    raise RuntimeError(
                        "Colab MCP stream interrupted "
                        f"(IncompleteRead: {len(exc.partial)} bytes read)"
                    ) from exc
                text = raw.decode("utf-8", errors="replace")
                return resp.status, resp_headers, text
        except urllib.error.HTTPError as exc:
            resp_headers = {k.lower(): v for k, v in exc.headers.items()} if exc.headers else {}
            text = exc.read().decode("utf-8", errors="replace")
            return exc.code, resp_headers, text

    @staticmethod
    def parse_mcp_body(text: str) -> dict[str, Any] | None:
        """Parse either plain JSON or Server-Sent Events (`text/event-stream`) MCP responses."""
        stripped = text.lstrip()
        if not stripped:
            return None
        if stripped.startswith("event:") or stripped.startswith("data:") or "\ndata:" in text:
            last_obj: dict[str, Any] | None = None
            for line in text.splitlines():
                if not line.startswith("data:"):
                    continue
                raw = line[5:].strip()
                if not raw or raw == "[DONE]":
                    continue
                try:
                    parsed = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                if isinstance(parsed, dict) and (
                    "id" in parsed or "result" in parsed or "error" in parsed
                ):
                    if parsed.get("error"):
                        err = parsed["error"]
                        message = err.get("message") if isinstance(err, dict) else str(err)
                        raise RuntimeError(redact_secrets(message or json.dumps(err)))
                    last_obj = parsed
            return last_obj

        parsed = json.loads(stripped)
        if isinstance(parsed, dict) and parsed.get("error"):
            err = parsed["error"]
            message = err.get("message") if isinstance(err, dict) else str(err)
            raise RuntimeError(redact_secrets(message or json.dumps(err)))
        return parsed

    def rpc(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        notify: bool = False,
        timeout_s: int = 660,
        _retried_auth: bool = False,
        _retried_session: bool = False,
    ) -> dict[str, Any] | None:
        payload: dict[str, Any] = {"jsonrpc": "2.0", "method": method, "params": params or {}}
        if not notify:
            payload["id"] = str(uuid.uuid4())

        status, resp_headers, text = self._raw_post(payload, timeout_s=timeout_s)
        sid = resp_headers.get("mcp-session-id")
        if sid:
            with self._session_lock:
                self._session_id = sid

        if status == 401 and not _retried_auth:
            self._tokens.invalidate()
            return self.rpc(
                method,
                params,
                notify=notify,
                timeout_s=timeout_s,
                _retried_auth=True,
                _retried_session=_retried_session,
            )

        with self._session_lock:
            has_session = bool(self._session_id)
        if status in (400, 404) and has_session and not _retried_session and method != "initialize":
            self.ensure_initialized(force=True)
            return self.rpc(
                method,
                params,
                notify=notify,
                timeout_s=timeout_s,
                _retried_auth=_retried_auth,
                _retried_session=True,
            )

        if status < 200 or status >= 300:
            raise RuntimeError(f"Colab MCP HTTP {status}: {redact_secrets(text[:400])}")
        if notify:
            return None
        return self.parse_mcp_body(text)

    def ensure_initialized(self, *, force: bool = False) -> None:
        with self._session_lock:
            if self._session_id and not force:
                return
            self._session_id = None
            self.rpc(
                "initialize",
                {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {"name": SERVER_NAME, "version": __version__},
                },
                timeout_s=60,
            )
            with contextlib.suppress(Exception):
                self.rpc("notifications/initialized", {}, notify=True, timeout_s=30)

    def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        timeout_s: int = 660,
        _retry_delay_s: float = 0.5,
    ) -> dict[str, Any]:
        self.ensure_initialized()
        is_delete = name in _IDEMPOTENT_DELETE_TOOLS
        if is_delete:
            attempts = 3
        elif name in _IDEMPOTENT_READ_TOOLS:
            attempts = 2
        else:
            attempts = 1
        resp: dict[str, Any] | None = None
        for attempt in range(attempts):
            try:
                resp = self.rpc(
                    "tools/call",
                    {"name": name, "arguments": arguments or {}},
                    timeout_s=timeout_s,
                )
                break
            except (
                TimeoutError,
                OSError,
                http.client.HTTPException,
                urllib.error.URLError,
                RuntimeError,
            ) as exc:
                if is_delete and isinstance(exc, RuntimeError) and _is_not_found_error(str(exc)):
                    if isinstance(arguments, dict) and arguments.get("name"):
                        self.invalidate_connection_info(str(arguments["name"]))
                    return {
                        "text": "already deleted",
                        "structured": {"already_deleted": True},
                        "is_error": False,
                    }
                is_transient_runtime_err = isinstance(exc, RuntimeError) and any(
                    marker in str(exc).lower() for marker in _TRANSIENT_MARKERS
                )
                retryable = not isinstance(exc, RuntimeError) or is_transient_runtime_err
                if retryable and attempt + 1 < attempts:
                    if _retry_delay_s > 0:
                        jitter = random.uniform(0.75, 1.25)
                        time.sleep(_retry_delay_s * (2**attempt) * jitter)
                    continue
                raise

        result = (resp or {}).get("result") or {}
        content_items = result.get("content") or []
        text = "\n".join(
            str(item.get("text", "")) for item in content_items if isinstance(item, dict)
        ).strip()
        structured = result.get("structuredContent")
        if structured is None and text.startswith("{"):
            try:
                structured = json.loads(text)
            except json.JSONDecodeError:
                structured = None
        is_error = bool(result.get("isError"))
        if is_delete:
            if isinstance(arguments, dict) and arguments.get("name"):
                self.invalidate_connection_info(str(arguments["name"]))
            if is_error and _is_not_found_error(text):
                return {
                    "text": "already deleted",
                    "structured": {"already_deleted": True},
                    "is_error": False,
                }
        return {
            "text": text,
            "structured": structured,
            "is_error": is_error,
        }

    def invalidate_connection_info(self, runtime_name: str | None = None) -> None:
        """Clear cached Jupyter proxy connectionInfo for one runtime or all runtimes."""
        with self._conn_lock:
            if runtime_name is None:
                self._conn_cache.clear()
                return
            full_name = (
                runtime_name if runtime_name.startswith("runtimes/") else f"runtimes/{runtime_name}"
            )
            self._conn_cache.pop(full_name, None)

    def get_connection_info(
        self,
        runtime_name: str,
        *,
        force_refresh: bool = False,
    ) -> dict[str, str]:
        full_name = (
            runtime_name if runtime_name.startswith("runtimes/") else f"runtimes/{runtime_name}"
        )
        if not force_refresh:
            with self._conn_lock:
                cached = self._conn_cache.get(full_name)
                if cached is not None and time.monotonic() < cached[0]:
                    return dict(cached[1])

        res = self.call_tool("get_runtime", {"name": full_name}, timeout_s=60)
        structured = res.get("structured") or {}
        conn = structured.get("connectionInfo") or {}
        url = str(conn.get("url", "")).rstrip("/")
        token = str(conn.get("token", ""))
        if not url or not token:
            raise RuntimeError(
                f"get_runtime returned no connectionInfo for {full_name}: "
                f"{redact_secrets(res['text'][:240])}"
            )
        expire_time = str(conn.get("expireTime", ""))
        info = {"url": url, "token": token, "expire_time": expire_time}

        ttl_s = _CONN_CACHE_MAX_TTL_S
        exp_epoch = _parse_iso_epoch(expire_time)
        if exp_epoch is not None:
            ttl_s = min(ttl_s, exp_epoch - time.time() - _CONN_EXPIRY_MARGIN_S)
        if ttl_s > 5.0:
            with self._conn_lock:
                self._conn_cache[full_name] = (time.monotonic() + ttl_s, dict(info))
        return info
