"""Direct binary file upload and streaming atomic download via Jupyter connectionInfo."""

from __future__ import annotations

import base64
import json
import os
import posixpath
import secrets
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from colab_headless_mcp.client import ColabUpstreamClient
from colab_headless_mcp.config import CHUNK_BYTES, DOWNLOAD_CHUNK_BYTES, redact_secrets


def normalize_remote_path(remote_path: str) -> str:
    """Validate and normalize a Colab filesystem path (relative paths anchor at `/content/`)."""
    if "\x00" in remote_path:
        raise ValueError("Invalid remote_path: null byte not allowed")
    cleaned = remote_path.replace("\\", "/").strip()
    parts = [part for part in cleaned.split("/") if part]
    if not parts or any(part == ".." for part in parts):
        raise ValueError(f"Invalid remote_path: {remote_path!r}")
    normalized = "/".join(parts)
    if remote_path.replace("\\", "/").strip().startswith("/"):
        return normalized
    if normalized == "content" or normalized.startswith("content/"):
        return normalized
    return f"content/{normalized}"


def _encode_rel_path(rel_path: str) -> str:
    return "/".join(urllib.parse.quote(segment, safe="") for segment in rel_path.split("/"))


def _jupyter_headers(token: str, *, is_json: bool = False) -> dict[str, str]:
    headers = {
        "X-Colab-Runtime-Proxy-Token": token,
        "Authorization": f"token {token}",
    }
    if is_json:
        headers["Content-Type"] = "application/json"
    return headers


def _jupyter_request(
    url: str,
    token: str,
    *,
    method: str = "GET",
    json_body: dict[str, Any] | None = None,
    timeout_s: int = 300,
) -> tuple[int, bytes]:
    data = json.dumps(json_body).encode("utf-8") if json_body is not None else None
    headers = _jupyter_headers(token, is_json=json_body is not None)
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


def upload_file(
    client: ColabUpstreamClient,
    runtime_name: str,
    local_path: str,
    remote_path: str,
    *,
    chunk_bytes: int = CHUNK_BYTES,
) -> dict[str, Any]:
    """Upload a local file to Colab via Jupyter Contents API (4 MiB base64 chunks)."""
    src = Path(local_path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Local file not found: {src}")
    rel = normalize_remote_path(remote_path)
    conn = client.get_connection_info(runtime_name)
    token = conn["token"]

    parent_dir = posixpath.dirname(rel)
    if parent_dir and parent_dir != ".":
        current = ""
        for part in parent_dir.split("/"):
            if not part:
                continue
            current = f"{current}/{part}" if current else part
            status, body = _jupyter_request(
                f"{conn['url']}/api/contents/{_encode_rel_path(current)}",
                token,
                method="PUT",
                json_body={"type": "directory"},
            )
            if status not in (200, 201, 409):
                detail = redact_secrets(body.decode("utf-8", "replace")[:200], (token,))
                raise RuntimeError(f"mkdir /{current} failed ({status}): {detail}")

    api_url = f"{conn['url']}/api/contents/{_encode_rel_path(rel)}"
    total_size = src.stat().st_size

    with src.open("rb") as handle:
        if total_size <= chunk_bytes:
            b64 = base64.b64encode(handle.read()).decode("ascii")
            status, body = _jupyter_request(
                api_url,
                token,
                method="PUT",
                json_body={"type": "file", "format": "base64", "content": b64},
            )
            if status not in (200, 201):
                detail = redact_secrets(body.decode("utf-8", "replace")[:240], (token,))
                raise RuntimeError(f"Upload /{rel} failed ({status}): {detail}")
        else:
            total_chunks = (total_size + chunk_bytes - 1) // chunk_bytes
            for chunk_index in range(total_chunks):
                block = handle.read(chunk_bytes)
                jupyter_chunk = -1 if chunk_index == total_chunks - 1 else chunk_index + 1
                b64 = base64.b64encode(block).decode("ascii")
                status, body = _jupyter_request(
                    api_url,
                    token,
                    method="PUT",
                    json_body={
                        "type": "file",
                        "format": "base64",
                        "chunk": jupyter_chunk,
                        "content": b64,
                    },
                )
                if status not in (200, 201):
                    detail = redact_secrets(body.decode("utf-8", "replace")[:240], (token,))
                    raise RuntimeError(
                        f"Upload chunk {chunk_index + 1}/{total_chunks} failed ({status}): {detail}"
                    )

    return {"ok": True, "remote_path": f"/{rel}", "bytes": total_size}


def download_file(
    client: ColabUpstreamClient,
    runtime_name: str,
    remote_path: str,
    local_path: str,
    *,
    chunk_bytes: int = DOWNLOAD_CHUNK_BYTES,
) -> dict[str, Any]:
    """Stream-download a file from Colab atomically via staging `.part` + `os.replace`."""
    rel = normalize_remote_path(remote_path)
    dest = Path(local_path).expanduser().resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    conn = client.get_connection_info(runtime_name)
    token = conn["token"]
    encoded_rel = _encode_rel_path(rel)

    staging = dest.with_name(f".{dest.name}.{os.getpid()}.{secrets.token_hex(4)}.part")
    files_status = 0
    try:
        req = urllib.request.Request(
            f"{conn['url']}/files/{encoded_rel}",
            headers=_jupyter_headers(token),
            method="GET",
        )
        try:
            with urllib.request.urlopen(req, timeout=600) as resp:
                files_status = resp.status
                if files_status == 200:
                    written = 0
                    with staging.open("wb") as out_handle:
                        while block := resp.read(chunk_bytes):
                            out_handle.write(block)
                            written += len(block)
                    os.replace(staging, dest)
                    return {
                        "ok": True,
                        "remote_path": f"/{rel}",
                        "local_path": str(dest),
                        "bytes": written,
                        "via": "files",
                    }
        except urllib.error.HTTPError as exc:
            files_status = exc.code

        status2, raw2 = _jupyter_request(
            f"{conn['url']}/api/contents/{encoded_rel}?content=1",
            token,
            timeout_s=600,
        )
        if status2 != 200:
            detail = redact_secrets(raw2.decode("utf-8", "replace")[:240], (token,))
            raise RuntimeError(
                f"Download /{rel} failed (files={files_status}, contents={status2}): {detail}"
            )
        obj = json.loads(raw2.decode("utf-8"))
        content = obj.get("content", "")
        data = base64.b64decode(content) if obj.get("format") == "base64" else content.encode()
        staging.write_bytes(data)
        os.replace(staging, dest)
        return {
            "ok": True,
            "remote_path": f"/{rel}",
            "local_path": str(dest),
            "bytes": len(data),
            "via": "contents",
        }
    finally:
        staging.unlink(missing_ok=True)
