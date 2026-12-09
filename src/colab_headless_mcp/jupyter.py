"""Direct binary file transfer and non-blocking Jupyter REST inspection via connectionInfo."""

from __future__ import annotations

import base64
import concurrent.futures
import fnmatch
import http.client
import json
import os
import posixpath
import re
import secrets
import tarfile
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from colab_headless_mcp.client import ColabUpstreamClient
from colab_headless_mcp.config import CHUNK_BYTES, DOWNLOAD_CHUNK_BYTES, redact_secrets

MAX_TAIL_BYTES = 2 * 1024 * 1024
_CONTENT_RANGE_TOTAL_RE = re.compile(r"/(\d+)$")
KERNEL_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
_RETRYABLE_HTTP_STATUS: frozenset[int] = frozenset({429, 502, 503, 504})
DEFAULT_UPLOAD_EXCLUDES: tuple[str, ...] = (
    ".git",
    "__pycache__",
    ".venv",
    ".pytest_cache",
    ".ruff_cache",
    ".mypy_cache",
    "node_modules",
    "*.pyc",
    ".DS_Store",
)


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
    retries: int = 3,
    _retry_delay_s: float = 0.5,
) -> tuple[int, bytes]:
    data = json.dumps(json_body).encode("utf-8") if json_body is not None else None
    headers = _jupyter_headers(token, is_json=json_body is not None)
    attempts = max(1, int(retries))
    last_exc: Exception | None = None
    last_result: tuple[int, bytes] | None = None

    for attempt in range(attempts):
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                status, body = resp.status, resp.read()
        except urllib.error.HTTPError as exc:
            status, body = exc.code, exc.read()
        except (TimeoutError, OSError, http.client.HTTPException, urllib.error.URLError) as exc:
            last_exc = exc
            if attempt + 1 < attempts:
                if _retry_delay_s > 0:
                    time.sleep(_retry_delay_s * (2**attempt))
                continue
            raise

        last_result = (status, body)
        if status in _RETRYABLE_HTTP_STATUS and attempt + 1 < attempts:
            if _retry_delay_s > 0:
                time.sleep(_retry_delay_s * (2**attempt))
            continue
        return status, body

    if last_result is not None:
        return last_result
    assert last_exc is not None
    raise last_exc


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


def _should_exclude(rel_posix: str, patterns: Sequence[str]) -> bool:
    parts = rel_posix.split("/")
    for pattern in patterns:
        if not pattern:
            continue
        if fnmatch.fnmatch(rel_posix, pattern) or any(
            fnmatch.fnmatch(part, pattern) for part in parts
        ):
            return True
    return False


def _collect_directory_files(
    src_root: Path,
    exclude_patterns: tuple[str, ...],
) -> tuple[list[tuple[Path, str]], int]:
    """Collect `(resolved_path, rel_posix)` pairs under `src_root`, rejecting escaping symlinks."""
    files: list[tuple[Path, str]] = []
    skipped = 0
    for item in sorted(src_root.rglob("*")):
        if not item.is_file():
            continue
        rel_sub = item.relative_to(src_root).as_posix()
        if exclude_patterns and _should_exclude(rel_sub, exclude_patterns):
            skipped += 1
            continue
        resolved = item.resolve()
        try:
            resolved.relative_to(src_root)
        except ValueError as exc:
            raise ValueError(f"Refusing to upload symlink outside source root: {item}") from exc
        files.append((resolved, rel_sub))
    return files, skipped


def upload_directory(
    client: ColabUpstreamClient,
    runtime_name: str,
    local_path: str,
    remote_path: str,
    *,
    chunk_bytes: int = CHUNK_BYTES,
    exclude: Sequence[str] | None = None,
    concurrency: int = 4,
) -> dict[str, Any]:
    """Recursively upload a local directory tree to Colab via bounded concurrent Jupyter REST."""
    src_root = Path(local_path).expanduser().resolve()
    if not src_root.is_dir():
        raise FileNotFoundError(f"Local directory not found: {src_root}")
    rel_root = normalize_remote_path(remote_path)
    exclude_patterns = DEFAULT_UPLOAD_EXCLUDES if exclude is None else tuple(exclude)
    file_items, files_skipped = _collect_directory_files(src_root, exclude_patterns)
    conn = client.get_connection_info(runtime_name)

    # Pre-create all unique target directories sequentially to avoid concurrent mkdir races.
    _ensure_remote_dir(conn, rel_root)
    created_dirs: set[str] = {rel_root}
    parent_dirs: set[str] = set()
    for _, rel_sub in file_items:
        parent = posixpath.dirname(f"{rel_root}/{rel_sub}")
        if parent and parent != "." and parent not in created_dirs:
            parent_dirs.add(parent)
    for parent in sorted(parent_dirs):
        _ensure_remote_dir(conn, parent)
        cur = ""
        for part in parent.split("/"):
            if not part:
                continue
            cur = f"{cur}/{part}" if cur else part
            created_dirs.add(cur)

    workers = max(1, min(8, int(concurrency)))

    def _upload_one(pair: tuple[Path, str]) -> int:
        resolved, rel_sub = pair
        res = _upload_file_with_conn(
            conn,
            resolved,
            f"{rel_root}/{rel_sub}",
            chunk_bytes=chunk_bytes,
            created_dirs=created_dirs,
        )
        return int(res["bytes"])

    if workers <= 1 or len(file_items) <= 1:
        total_bytes = sum(_upload_one(pair) for pair in file_items)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            total_bytes = sum(pool.map(_upload_one, file_items))

    return {
        "ok": True,
        "remote_path": f"/{rel_root}",
        "files": len(file_items),
        "skipped": files_skipped,
        "bytes": total_bytes,
        "concurrency": workers,
    }


def pack_directory_tar_gz(
    local_path: str,
    *,
    exclude: Sequence[str] | None = None,
) -> tuple[Path, int, int, int]:
    """Pack a filtered local directory into a temporary `.tar.gz` archive.

    Returns `(archive_path, files_count, skipped_count, raw_bytes)`. Caller must unlink
    `archive_path` when done.
    """
    src_root = Path(local_path).expanduser().resolve()
    if not src_root.is_dir():
        raise FileNotFoundError(f"Local directory not found: {src_root}")
    exclude_patterns = DEFAULT_UPLOAD_EXCLUDES if exclude is None else tuple(exclude)
    file_items, files_skipped = _collect_directory_files(src_root, exclude_patterns)

    fd, tmp_name = tempfile.mkstemp(prefix="colab-pack-", suffix=".tar.gz")
    os.close(fd)
    archive_path = Path(tmp_name)
    raw_bytes = 0
    try:
        with tarfile.open(archive_path, "w:gz") as tf:
            for resolved, rel_sub in file_items:
                raw_bytes += resolved.stat().st_size
                tf.add(resolved, arcname=rel_sub, recursive=False)
    except Exception:
        archive_path.unlink(missing_ok=True)
        raise
    return archive_path, len(file_items), files_skipped, raw_bytes


def build_unpack_tar_code(remote_tar_path: str, remote_dest_dir: str) -> str:
    """Generate safe Colab kernel code to unpack a `.tar.gz` archive with traversal guards."""
    tar_rel = normalize_remote_path(remote_tar_path)
    dest_rel = normalize_remote_path(remote_dest_dir)
    tar_abs = f"/{tar_rel}"
    dest_abs = f"/{dest_rel}"
    return (
        "import os, tarfile\n"
        f"_tar = {tar_abs!r}\n"
        f"_dest = os.path.realpath({dest_abs!r})\n"
        "os.makedirs(_dest, exist_ok=True)\n"
        "try:\n"
        "    with tarfile.open(_tar, 'r:gz') as _tf:\n"
        "        for _m in _tf.getmembers():\n"
        "            if _m.issym() or _m.islnk() or _m.isdev():\n"
        "                raise ValueError(f'Unsafe tar member type: {_m.name}')\n"
        "            _target = os.path.realpath(os.path.join(_dest, _m.name))\n"
        "            if _target != _dest and not _target.startswith(_dest + os.sep):\n"
        "                raise ValueError(f'Tar path traversal blocked: {_m.name}')\n"
        "        _tf.extractall(_dest)\n"
        "finally:\n"
        "    try:\n"
        "        os.unlink(_tar)\n"
        "    except OSError:\n"
        "        pass\n"
        "print('UNPACK_OK')\n"
    )


def _download_file_with_conn(
    conn: dict[str, str],
    rel: str,
    dest: Path,
    *,
    chunk_bytes: int = DOWNLOAD_CHUNK_BYTES,
    retries: int = 3,
    _retry_delay_s: float = 0.5,
) -> dict[str, Any]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    token = conn["token"]
    encoded_rel = _encode_rel_path(rel)

    staging = dest.with_name(f".{dest.name}.{os.getpid()}.{secrets.token_hex(4)}.part")
    files_status = 0
    attempts = max(1, int(retries))
    try:
        for attempt in range(attempts):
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
                    if files_status in _RETRYABLE_HTTP_STATUS and attempt + 1 < attempts:
                        if _retry_delay_s > 0:
                            time.sleep(_retry_delay_s * (2**attempt))
                        continue
                    break
            except urllib.error.HTTPError as exc:
                files_status = exc.code
                if files_status in _RETRYABLE_HTTP_STATUS and attempt + 1 < attempts:
                    if _retry_delay_s > 0:
                        time.sleep(_retry_delay_s * (2**attempt))
                    continue
                break
            except (TimeoutError, OSError, http.client.HTTPException, urllib.error.URLError):
                if attempt + 1 < attempts:
                    if _retry_delay_s > 0:
                        time.sleep(_retry_delay_s * (2**attempt))
                    continue
                raise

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
    concurrency: int = 4,
) -> dict[str, Any]:
    """Recursively download a remote Colab directory via bounded concurrent Jupyter REST."""
    rel_root = normalize_remote_path(remote_path)
    dest_root = Path(local_path).expanduser().resolve()
    dest_root.mkdir(parents=True, exist_ok=True)
    conn = client.get_connection_info(runtime_name)
    token = conn["token"]

    pending_files: list[tuple[str, Path]] = []

    def _walk(cur_rel: str, cur_dest: Path) -> None:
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
                pending_files.append((child_rel, child_dest))

    _walk(rel_root, dest_root)
    workers = max(1, min(8, int(concurrency)))

    def _dl_one(pair: tuple[str, Path]) -> int:
        child_rel, child_dest = pair
        res = _download_file_with_conn(conn, child_rel, child_dest, chunk_bytes=chunk_bytes)
        return int(res["bytes"])

    if workers <= 1 or len(pending_files) <= 1:
        total_bytes = sum(_dl_one(pair) for pair in pending_files)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            total_bytes = sum(pool.map(_dl_one, pending_files))

    return {
        "ok": True,
        "remote_path": f"/{rel_root}",
        "local_path": str(dest_root),
        "files": len(pending_files),
        "bytes": total_bytes,
        "concurrency": workers,
    }


def _refresh_connection_info(
    client: ColabUpstreamClient,
    runtime_name: str,
) -> dict[str, str]:
    try:
        return client.get_connection_info(runtime_name, force_refresh=True)
    except TypeError:
        return client.get_connection_info(runtime_name)


def _jupyter_files_get(
    client: ColabUpstreamClient,
    runtime_name: str,
    encoded_rel: str,
    *,
    conn: dict[str, str] | None = None,
    extra_headers: dict[str, str] | None = None,
    timeout_s: int = 30,
    retries: int = 3,
    _retry_delay_s: float = 0.5,
) -> tuple[int, dict[str, str], bytes, dict[str, str]]:
    """GET `/files/<rel>` with transient timeout/5xx retry and stale proxy JWT refresh."""
    info = client.get_connection_info(runtime_name) if conn is None else conn
    attempts = max(1, int(retries))
    refreshed_auth = False

    for attempt in range(attempts):
        headers = _jupyter_headers(info["token"])
        if extra_headers:
            headers.update(extra_headers)
        req = urllib.request.Request(
            f"{info['url']}/files/{encoded_rel}",
            headers=headers,
            method="GET",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                resp_headers = {
                    k.lower(): str(v) for k, v in (getattr(resp, "headers", None) or {}).items()
                }
                status, body = resp.status, resp.read()
        except urllib.error.HTTPError as exc:
            resp_headers = {k.lower(): str(v) for k, v in (exc.headers or {}).items()}
            status, body = exc.code, exc.read()
        except (TimeoutError, OSError, http.client.HTTPException, urllib.error.URLError):
            if attempt + 1 < attempts:
                info = _refresh_connection_info(client, runtime_name)
                if _retry_delay_s > 0:
                    time.sleep(_retry_delay_s * (2**attempt))
                continue
            raise

        if status in (401, 403) and not refreshed_auth and attempt + 1 < attempts:
            refreshed_auth = True
            info = _refresh_connection_info(client, runtime_name)
            continue
        if status in _RETRYABLE_HTTP_STATUS and attempt + 1 < attempts:
            if _retry_delay_s > 0:
                time.sleep(_retry_delay_s * (2**attempt))
            continue
        return status, resp_headers, body, info

    raise RuntimeError(f"GET /files/{encoded_rel} exhausted {attempts} attempts")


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
    if status in (401, 403):
        conn = _refresh_connection_info(client, runtime_name)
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


def _resolve_target_kernel(
    client: ColabUpstreamClient,
    runtime_name: str,
    *,
    kernel_id: str | None = None,
    prefer_busy: bool = False,
    conn: dict[str, str] | None = None,
) -> tuple[dict[str, str], str]:
    info = client.get_connection_info(runtime_name) if conn is None else conn
    if kernel_id and kernel_id.strip():
        kid = kernel_id.strip()
        if not KERNEL_ID_RE.match(kid):
            raise ValueError(f"Invalid kernel_id {kernel_id!r}")
        return info, kid
    token = info["token"]
    status, body = _jupyter_request(f"{info['url']}/api/kernels", token, timeout_s=15)
    if status != 200:
        detail = redact_secrets(body.decode("utf-8", "replace")[:240], (token,))
        raise RuntimeError(f"GET /api/kernels failed ({status}): {detail}")
    raw = json.loads(body.decode("utf-8"))
    kernels = [item for item in (raw if isinstance(raw, list) else []) if isinstance(item, dict)]
    if not kernels:
        raise RuntimeError(f"No active Jupyter kernel found on {runtime_name}")
    chosen = kernels[0]
    if prefer_busy:
        for item in kernels:
            if str(item.get("execution_state", "")).lower() == "busy":
                chosen = item
                break
    kid = str(chosen.get("id", "")).strip()
    if not KERNEL_ID_RE.match(kid):
        raise RuntimeError(f"Invalid kernel id returned by Jupyter: {kid!r}")
    return info, kid


def interrupt_kernel(
    client: ColabUpstreamClient,
    runtime_name: str,
    *,
    kernel_id: str | None = None,
    timeout_s: int = 30,
) -> dict[str, Any]:
    """Send a non-blocking Jupyter REST interrupt signal to a busy or target kernel."""
    info, kid = _resolve_target_kernel(
        client, runtime_name, kernel_id=kernel_id, prefer_busy=True
    )
    token = info["token"]
    status, body = _jupyter_request(
        f"{info['url']}/api/kernels/{urllib.parse.quote(kid, safe='')}/interrupt",
        token,
        method="POST",
        timeout_s=timeout_s,
        retries=2,
    )
    if status not in (200, 202, 204):
        detail = redact_secrets(body.decode("utf-8", "replace")[:240], (token,))
        raise RuntimeError(f"POST /api/kernels/{kid}/interrupt failed ({status}): {detail}")
    return {
        "ok": True,
        "runtime": runtime_name,
        "action": "interrupt",
        "kernel_id": kid,
        "status_code": status,
    }


def restart_kernel(
    client: ColabUpstreamClient,
    runtime_name: str,
    *,
    kernel_id: str | None = None,
    timeout_s: int = 60,
) -> dict[str, Any]:
    """Restart a Colab Jupyter kernel via REST without destroying the VM or /tmp disk."""
    info, kid = _resolve_target_kernel(
        client, runtime_name, kernel_id=kernel_id, prefer_busy=False
    )
    token = info["token"]
    status, body = _jupyter_request(
        f"{info['url']}/api/kernels/{urllib.parse.quote(kid, safe='')}/restart",
        token,
        method="POST",
        timeout_s=timeout_s,
        retries=1,
    )
    if status not in (200, 202, 204):
        detail = redact_secrets(body.decode("utf-8", "replace")[:240], (token,))
        raise RuntimeError(f"POST /api/kernels/{kid}/restart failed ({status}): {detail}")
    return {
        "ok": True,
        "runtime": runtime_name,
        "action": "restart",
        "kernel_id": kid,
        "status_code": status,
    }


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
    if status in (401, 403):
        conn = _refresh_connection_info(client, runtime_name)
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
    retries: int = 3,
    _retry_delay_s: float = 0.5,
) -> bytes:
    """Read a small remote file via `/files` (with `/api/contents` fallback, non-blocking)."""
    rel = normalize_remote_path(remote_path)
    encoded_rel = _encode_rel_path(rel)
    files_status, _headers, body, info = _jupyter_files_get(
        client,
        runtime_name,
        encoded_rel,
        conn=conn,
        timeout_s=timeout_s,
        retries=retries,
        _retry_delay_s=_retry_delay_s,
    )
    if files_status == 200:
        return body

    token = info["token"]
    status2, raw2 = _jupyter_request(
        f"{info['url']}/api/contents/{encoded_rel}?content=1",
        token,
        timeout_s=timeout_s,
        retries=retries,
        _retry_delay_s=_retry_delay_s,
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
    retries: int = 3,
    _retry_delay_s: float = 0.5,
) -> dict[str, Any]:
    """Read the last `tail_bytes` of a remote file via HTTP Range (non-blocking)."""
    n_bytes = int(tail_bytes)
    if n_bytes < 1 or n_bytes > MAX_TAIL_BYTES:
        raise ValueError(f"tail_bytes must be between 1 and {MAX_TAIL_BYTES}, got {n_bytes}")
    rel = normalize_remote_path(remote_path)
    encoded_rel = _encode_rel_path(rel)

    status, resp_headers, raw, info = _jupyter_files_get(
        client,
        runtime_name,
        encoded_rel,
        conn=conn,
        extra_headers={"Range": f"bytes=-{n_bytes}"},
        timeout_s=timeout_s,
        retries=retries,
        _retry_delay_s=_retry_delay_s,
    )
    token = info["token"]
    if status == 206:
        content_range = resp_headers.get("content-range", "")
        match = _CONTENT_RANGE_TOTAL_RE.search(content_range)
        total_bytes = int(match.group(1)) if match else len(raw)
        data = raw
    elif status == 200:
        total_bytes = len(raw)
        data = raw[-n_bytes:]
    elif status == 404:
        raise FileNotFoundError(f"Remote file not found: /{rel}")
    elif status == 416:
        # Empty file or negative range larger than file: fall back to plain read.
        full = read_remote_bytes(
            client,
            runtime_name,
            remote_path,
            conn=info,
            timeout_s=timeout_s,
            retries=retries,
            _retry_delay_s=_retry_delay_s,
        )
        total_bytes = len(full)
        data = full[-n_bytes:]
    else:
        detail = redact_secrets(raw.decode("utf-8", "replace")[:240], (token,))
        raise RuntimeError(f"Tail /{rel} failed ({status}): {detail}")

    text = redact_secrets(data.decode("utf-8", errors="replace"), (token,))
    return {
        "ok": True,
        "remote_path": f"/{rel}",
        "offset": max(0, total_bytes - len(data)),
        "next_offset": total_bytes,
        "total_bytes": total_bytes,
        "returned_bytes": len(data),
        "truncated": total_bytes > len(data),
        "text": text,
    }


def read_remote_range(
    client: ColabUpstreamClient,
    runtime_name: str,
    remote_path: str,
    *,
    offset: int = 0,
    max_bytes: int = 16384,
    conn: dict[str, str] | None = None,
    timeout_s: int = 30,
    retries: int = 3,
    _retry_delay_s: float = 0.5,
) -> dict[str, Any]:
    """Read up to `max_bytes` starting at byte `offset` via HTTP Range (non-blocking)."""
    start_offset = int(offset)
    if start_offset < 0:
        raise ValueError(f"offset must be >= 0, got {start_offset}")
    n_bytes = int(max_bytes)
    if n_bytes < 1 or n_bytes > MAX_TAIL_BYTES:
        raise ValueError(f"max_bytes must be between 1 and {MAX_TAIL_BYTES}, got {n_bytes}")
    rel = normalize_remote_path(remote_path)
    encoded_rel = _encode_rel_path(rel)

    end_offset = start_offset + n_bytes - 1
    status, resp_headers, raw, info = _jupyter_files_get(
        client,
        runtime_name,
        encoded_rel,
        conn=conn,
        extra_headers={"Range": f"bytes={start_offset}-{end_offset}"},
        timeout_s=timeout_s,
        retries=retries,
        _retry_delay_s=_retry_delay_s,
    )
    token = info["token"]
    if status == 206:
        content_range = resp_headers.get("content-range", "")
        match = _CONTENT_RANGE_TOTAL_RE.search(content_range)
        total_bytes = int(match.group(1)) if match else start_offset + len(raw)
        data = raw
    elif status == 200:
        total_bytes = len(raw)
        data = raw[start_offset : start_offset + n_bytes]
    elif status == 404:
        raise FileNotFoundError(f"Remote file not found: /{rel}")
    elif status == 416:
        content_range = resp_headers.get("content-range", "")
        match = _CONTENT_RANGE_TOTAL_RE.search(content_range)
        if match:
            total_bytes = int(match.group(1))
            data = b""
        else:
            full = read_remote_bytes(
                client,
                runtime_name,
                remote_path,
                conn=info,
                timeout_s=timeout_s,
                retries=retries,
                _retry_delay_s=_retry_delay_s,
            )
            total_bytes = len(full)
            data = full[start_offset : start_offset + n_bytes]
    else:
        detail = redact_secrets(raw.decode("utf-8", "replace")[:240], (token,))
        raise RuntimeError(f"Range read /{rel} failed ({status}): {detail}")

    if start_offset <= total_bytes:
        next_offset = min(total_bytes, start_offset + len(data))
    else:
        next_offset = start_offset
    text = redact_secrets(data.decode("utf-8", errors="replace"), (token,))
    return {
        "ok": True,
        "remote_path": f"/{rel}",
        "offset": start_offset,
        "next_offset": next_offset,
        "total_bytes": total_bytes,
        "returned_bytes": len(data),
        "eof": next_offset >= total_bytes,
        "truncated": next_offset < total_bytes,
        "text": text,
    }
