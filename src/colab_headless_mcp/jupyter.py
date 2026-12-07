"""Direct binary file transfer and non-blocking Jupyter REST inspection via connectionInfo."""

from __future__ import annotations

import base64
import json
import os
import posixpath
import re
import secrets
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from colab_headless_mcp.client import ColabUpstreamClient
from colab_headless_mcp.config import CHUNK_BYTES, DOWNLOAD_CHUNK_BYTES, redact_secrets

MAX_TAIL_BYTES = 2 * 1024 * 1024
_CONTENT_RANGE_TOTAL_RE = re.compile(r"/(\d+)$")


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


def _ensure_remote_dir(conn: dict[str, str], rel_dir: str) -> None:
    if not rel_dir or rel_dir == ".":
        return
    token = conn["token"]
    current = ""
    for part in rel_dir.split("/"):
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


def _upload_file_with_conn(
    conn: dict[str, str],
    src: Path,
    rel: str,
    *,
    chunk_bytes: int = CHUNK_BYTES,
    created_dirs: set[str] | None = None,
) -> dict[str, Any]:
    token = conn["token"]
    parent_dir = posixpath.dirname(rel)
    needs_dir = parent_dir and parent_dir != "."
    if needs_dir and (created_dirs is None or parent_dir not in created_dirs):
        _ensure_remote_dir(conn, parent_dir)
        if created_dirs is not None:
            cur = ""
            for part in parent_dir.split("/"):
                if not part:
                    continue
                cur = f"{cur}/{part}" if cur else part
                created_dirs.add(cur)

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
    return _upload_file_with_conn(conn, src, rel, chunk_bytes=chunk_bytes)


def upload_directory(
    client: ColabUpstreamClient,
    runtime_name: str,
    local_path: str,
    remote_path: str,
    *,
    chunk_bytes: int = CHUNK_BYTES,
) -> dict[str, Any]:
    """Recursively upload a local directory tree to Colab via Jupyter Contents API."""
    src_root = Path(local_path).expanduser().resolve()
    if not src_root.is_dir():
        raise FileNotFoundError(f"Local directory not found: {src_root}")
    rel_root = normalize_remote_path(remote_path)
    conn = client.get_connection_info(runtime_name)
    _ensure_remote_dir(conn, rel_root)
    created_dirs: set[str] = {rel_root}

    files_uploaded = 0
    total_bytes = 0
    for item in sorted(src_root.rglob("*")):
        if not item.is_file():
            continue
        resolved = item.resolve()
        try:
            resolved.relative_to(src_root)
        except ValueError as exc:
            raise ValueError(f"Refusing to upload symlink outside source root: {item}") from exc
        rel_sub = item.relative_to(src_root).as_posix()
        res = _upload_file_with_conn(
            conn,
            resolved,
            f"{rel_root}/{rel_sub}",
            chunk_bytes=chunk_bytes,
            created_dirs=created_dirs,
        )
        files_uploaded += 1
        total_bytes += int(res["bytes"])

    return {
        "ok": True,
        "remote_path": f"/{rel_root}",
        "files": files_uploaded,
        "bytes": total_bytes,
    }


def _download_file_with_conn(
    conn: dict[str, str],
    rel: str,
    dest: Path,
    *,
    chunk_bytes: int = DOWNLOAD_CHUNK_BYTES,
) -> dict[str, Any]:
    dest.parent.mkdir(parents=True, exist_ok=True)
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
    conn = client.get_connection_info(runtime_name)
    return _download_file_with_conn(conn, rel, dest, chunk_bytes=chunk_bytes)


def _validate_entry_name(name: str) -> str:
    if not name or "/" in name or "\\" in name or name in (".", "..") or "\x00" in name:
        raise ValueError(f"Unsafe remote entry name: {name!r}")
    return name


def download_directory(
    client: ColabUpstreamClient,
    runtime_name: str,
    remote_path: str,
    local_path: str,
    *,
    chunk_bytes: int = DOWNLOAD_CHUNK_BYTES,
) -> dict[str, Any]:
    """Recursively download a remote Colab directory via Jupyter Contents + Files APIs."""
    rel_root = normalize_remote_path(remote_path)
    dest_root = Path(local_path).expanduser().resolve()
    dest_root.mkdir(parents=True, exist_ok=True)
    conn = client.get_connection_info(runtime_name)
    token = conn["token"]

    files_downloaded = 0
    total_bytes = 0

    def _walk(cur_rel: str, cur_dest: Path) -> None:
        nonlocal files_downloaded, total_bytes
        status, body = _jupyter_request(
            f"{conn['url']}/api/contents/{_encode_rel_path(cur_rel)}?content=1",
            token,
            timeout_s=60,
        )
        if status != 200:
            detail = redact_secrets(body.decode("utf-8", "replace")[:240], (token,))
            raise RuntimeError(f"List /{cur_rel} failed ({status}): {detail}")
        obj = json.loads(body.decode("utf-8"))
        if obj.get("type") != "directory":
            raise ValueError(f"Remote path /{cur_rel} is not a directory (type={obj.get('type')})")
        cur_dest.mkdir(parents=True, exist_ok=True)
        for entry in obj.get("content") or []:
            if not isinstance(entry, dict):
                continue
            name = _validate_entry_name(str(entry.get("name", "")))
            child_rel = f"{cur_rel}/{name}"
            child_dest = cur_dest / name
            if entry.get("type") == "directory":
                _walk(child_rel, child_dest)
            else:
                res = _download_file_with_conn(conn, child_rel, child_dest, chunk_bytes=chunk_bytes)
                files_downloaded += 1
                total_bytes += int(res["bytes"])

    _walk(rel_root, dest_root)
    return {
        "ok": True,
        "remote_path": f"/{rel_root}",
        "local_path": str(dest_root),
        "files": files_downloaded,
        "bytes": total_bytes,
    }


def list_kernels(
    client: ColabUpstreamClient,
    runtime_name: str,
    *,
    timeout_s: int = 15,
) -> list[dict[str, Any]]:
    """Query active Jupyter kernels without blocking on Python kernel execution."""
    conn = client.get_connection_info(runtime_name)
    token = conn["token"]
    status, body = _jupyter_request(f"{conn['url']}/api/kernels", token, timeout_s=timeout_s)
    if status != 200:
        detail = redact_secrets(body.decode("utf-8", "replace")[:240], (token,))
        raise RuntimeError(f"GET /api/kernels failed ({status}): {detail}")
    raw = json.loads(body.decode("utf-8"))
    if not isinstance(raw, list):
        return []
    out: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        out.append(
            {
                "id": str(item.get("id", "")),
                "name": str(item.get("name", "")),
                "execution_state": str(item.get("execution_state", "unknown")),
                "last_activity": str(item.get("last_activity", "")),
                "connections": int(item.get("connections", 0) or 0),
            }
        )
    return out


def list_remote_dir(
    client: ColabUpstreamClient,
    runtime_name: str,
    remote_path: str = "/content",
    *,
    timeout_s: int = 30,
) -> dict[str, Any]:
    """List files and subdirectories on Colab via Jupyter Contents API (non-blocking)."""
    cleaned = remote_path.replace("\\", "/").strip()
    if cleaned == "/":
        rel = ""
        display_path = "/"
    else:
        rel = normalize_remote_path(remote_path)
        display_path = f"/{rel}"
    conn = client.get_connection_info(runtime_name)
    token = conn["token"]
    url = (
        f"{conn['url']}/api/contents/{_encode_rel_path(rel)}?content=1"
        if rel
        else f"{conn['url']}/api/contents?content=1"
    )
    status, body = _jupyter_request(url, token, timeout_s=timeout_s)
    if status == 404:
        raise FileNotFoundError(f"Remote path not found: {display_path}")
    if status != 200:
        detail = redact_secrets(body.decode("utf-8", "replace")[:240], (token,))
        raise RuntimeError(f"List {display_path} failed ({status}): {detail}")
    obj = json.loads(body.decode("utf-8"))
    entry_type = str(obj.get("type", ""))
    if entry_type != "directory":
        return {
            "ok": True,
            "remote_path": display_path,
            "type": entry_type,
            "size": obj.get("size"),
            "last_modified": obj.get("last_modified"),
            "entries": [],
        }
    entries: list[dict[str, Any]] = []
    for item in obj.get("content") or []:
        if not isinstance(item, dict):
            continue
        entries.append(
            {
                "name": str(item.get("name", "")),
                "path": "/" + str(item.get("path", "")).lstrip("/"),
                "type": str(item.get("type", "")),
                "size": item.get("size"),
                "last_modified": item.get("last_modified"),
            }
        )
    entries.sort(key=lambda e: (e["type"] != "directory", e["name"]))
    return {
        "ok": True,
        "remote_path": display_path,
        "type": "directory",
        "count": len(entries),
        "entries": entries,
    }


def read_remote_bytes(
    client: ColabUpstreamClient,
    runtime_name: str,
    remote_path: str,
    *,
    conn: dict[str, str] | None = None,
    timeout_s: int = 30,
) -> bytes:
    """Read a small remote file via `/files` (with `/api/contents` fallback, non-blocking)."""
    rel = normalize_remote_path(remote_path)
    info = client.get_connection_info(runtime_name) if conn is None else conn
    token = info["token"]
    encoded_rel = _encode_rel_path(rel)

    req = urllib.request.Request(
        f"{info['url']}/files/{encoded_rel}",
        headers=_jupyter_headers(token),
        method="GET",
    )
    files_status = 0
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            if resp.status == 200:
                return resp.read()
            files_status = resp.status
    except urllib.error.HTTPError as exc:
        files_status = exc.code

    status2, raw2 = _jupyter_request(
        f"{info['url']}/api/contents/{encoded_rel}?content=1",
        token,
        timeout_s=timeout_s,
    )
    if status2 == 404:
        raise FileNotFoundError(f"Remote file not found: /{rel}")
    if status2 != 200:
        detail = redact_secrets(raw2.decode("utf-8", "replace")[:240], (token,))
        raise RuntimeError(
            f"Read /{rel} failed (files={files_status}, contents={status2}): {detail}"
        )
    obj = json.loads(raw2.decode("utf-8"))
    content = obj.get("content", "")
    return base64.b64decode(content) if obj.get("format") == "base64" else content.encode("utf-8")


def tail_remote_file(
    client: ColabUpstreamClient,
    runtime_name: str,
    remote_path: str,
    *,
    tail_bytes: int = 16384,
    conn: dict[str, str] | None = None,
    timeout_s: int = 30,
) -> dict[str, Any]:
    """Read the last `tail_bytes` of a remote file via HTTP Range (non-blocking)."""
    n_bytes = int(tail_bytes)
    if n_bytes < 1 or n_bytes > MAX_TAIL_BYTES:
        raise ValueError(f"tail_bytes must be between 1 and {MAX_TAIL_BYTES}, got {n_bytes}")
    rel = normalize_remote_path(remote_path)
    info = client.get_connection_info(runtime_name) if conn is None else conn
    token = info["token"]
    encoded_rel = _encode_rel_path(rel)

    headers = _jupyter_headers(token)
    headers["Range"] = f"bytes=-{n_bytes}"
    req = urllib.request.Request(
        f"{info['url']}/files/{encoded_rel}",
        headers=headers,
        method="GET",
    )
    data: bytes | None = None
    total_bytes: int | None = None
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read()
            if resp.status == 206:
                content_range = str(resp.headers.get("Content-Range", "") or "")
                match = _CONTENT_RANGE_TOTAL_RE.search(content_range)
                total_bytes = int(match.group(1)) if match else len(raw)
                data = raw
            else:
                total_bytes = len(raw)
                data = raw[-n_bytes:]
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            raise FileNotFoundError(f"Remote file not found: /{rel}") from exc
        if exc.code == 416:
            # Empty file or negative range larger than file: fall back to plain read.
            full = read_remote_bytes(
                client, runtime_name, remote_path, conn=info, timeout_s=timeout_s
            )
            total_bytes = len(full)
            data = full[-n_bytes:]
        else:
            detail = redact_secrets(exc.read().decode("utf-8", "replace")[:240], (token,))
            raise RuntimeError(f"Tail /{rel} failed ({exc.code}): {detail}") from exc

    assert data is not None and total_bytes is not None
    text = redact_secrets(data.decode("utf-8", errors="replace"), (token,))
    return {
        "ok": True,
        "remote_path": f"/{rel}",
        "total_bytes": total_bytes,
        "returned_bytes": len(data),
        "truncated": total_bytes > len(data),
        "text": text,
    }
