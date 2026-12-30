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
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from colab_headless_mcp.client import ColabUpstreamClient
from colab_headless_mcp.config import (
    CHUNK_BYTES,
    DOWNLOAD_CHUNK_BYTES,
    RequestCancelledError,
    redact_secrets,
)

MAX_TAIL_BYTES = 2 * 1024 * 1024
_CONTENT_RANGE_TOTAL_RE = re.compile(r"/(\d+)$")
KERNEL_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
HELD_SESSION_PREFIX = "held-"
_RETRYABLE_HTTP_STATUS: frozenset[int] = frozenset({429, 502, 503, 504})
DEFAULT_UPLOAD_EXCLUDES: tuple[str, ...] = (
    ".git",
    "__pycache__",
    ".venv",
    ".pytest_cache",
    ".ruff_cache",
    ".mypy_cache",
    "node_modules",
    "target",
    "dist",
    "build",
    "*.egg-info",
    "*.pyc",
    ".DS_Store",
    ".env",
    ".env.*",
    "client_secret*.json",
    "colab_oauth.json",
    "drive_token.json",
    "*.pem",
    "*.key",
)


def resolve_upload_excludes(
    exclude: Sequence[str] | None = None,
    *,
    use_default_excludes: bool | None = None,
) -> tuple[str, ...]:
    """Resolve effective upload exclude patterns.

    - `use_default_excludes=False`: use only `exclude` patterns (no defaults).
    - `use_default_excludes=None` and `exclude=[]`: disable defaults (legacy compatibility).
    - Otherwise: merge `DEFAULT_UPLOAD_EXCLUDES` + any extra patterns in `exclude`.
    """
    if use_default_excludes is False:
        return tuple(exclude or ())
    if use_default_excludes is None and exclude is not None and len(exclude) == 0:
        return ()
    merged: list[str] = list(DEFAULT_UPLOAD_EXCLUDES)
    seen = set(merged)
    for pattern in exclude or ():
        if pattern and pattern not in seen:
            seen.add(pattern)
            merged.append(pattern)
    return tuple(merged)


class _ConnBox:
    """Thread-safe holder that refreshes an expired Jupyter proxy JWT at most once per wave."""

    def __init__(self, client: ColabUpstreamClient, runtime_name: str) -> None:
        self._client = client
        self._runtime_name = runtime_name
        self._lock = threading.Lock()
        self._conn = client.get_connection_info(runtime_name)

    def get(self) -> dict[str, str]:
        with self._lock:
            return dict(self._conn)

    def refresh(self, failed_token: str) -> dict[str, str]:
        with self._lock:
            if self._conn.get("token") != failed_token:
                return dict(self._conn)
            self._conn = _refresh_connection_info(self._client, self._runtime_name)
            return dict(self._conn)


def _check_cancelled(cancel_event: threading.Event | None) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise RequestCancelledError("Transfer cancelled by client")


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


def _ensure_remote_dir(
    conn: dict[str, str],
    rel_dir: str,
    *,
    conn_box: _ConnBox | None = None,
) -> dict[str, str]:
    if not rel_dir or rel_dir == ".":
        return conn
    cur_conn = conn
    current = ""
    for part in rel_dir.split("/"):
        if not part:
            continue
        current = f"{current}/{part}" if current else part
        token = cur_conn["token"]
        status, body = _jupyter_request(
            f"{cur_conn['url']}/api/contents/{_encode_rel_path(current)}",
            token,
            method="PUT",
            json_body={"type": "directory"},
        )
        if status in (401, 403) and conn_box is not None:
            cur_conn = conn_box.refresh(token)
            token = cur_conn["token"]
            status, body = _jupyter_request(
                f"{cur_conn['url']}/api/contents/{_encode_rel_path(current)}",
                token,
                method="PUT",
                json_body={"type": "directory"},
            )
        if status not in (200, 201, 409):
            detail = redact_secrets(body.decode("utf-8", "replace")[:200], (token,))
            raise RuntimeError(f"mkdir /{current} failed ({status}): {detail}")
    return cur_conn


def _upload_file_with_conn(
    conn: dict[str, str],
    src: Path,
    rel: str,
    *,
    chunk_bytes: int = CHUNK_BYTES,
    created_dirs: set[str] | None = None,
    conn_box: _ConnBox | None = None,
    progress_cb: Callable[[float, float | None, str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    _check_cancelled(cancel_event)
    cur_conn = conn_box.get() if conn_box is not None else conn
    parent_dir = posixpath.dirname(rel)
    needs_dir = parent_dir and parent_dir != "."
    if needs_dir and (created_dirs is None or parent_dir not in created_dirs):
        cur_conn = _ensure_remote_dir(cur_conn, parent_dir, conn_box=conn_box)
        if created_dirs is not None:
            cur = ""
            for part in parent_dir.split("/"):
                if not part:
                    continue
                cur = f"{cur}/{part}" if cur else part
                created_dirs.add(cur)

    total_size = src.stat().st_size

    with src.open("rb") as handle:
        if total_size <= chunk_bytes:
            raw_bytes = handle.read()
            b64 = base64.b64encode(raw_bytes).decode("ascii")
            token = cur_conn["token"]
            api_url = f"{cur_conn['url']}/api/contents/{_encode_rel_path(rel)}"
            status, body = _jupyter_request(
                api_url,
                token,
                method="PUT",
                json_body={"type": "file", "format": "base64", "content": b64},
            )
            if status in (401, 403) and conn_box is not None:
                cur_conn = conn_box.refresh(token)
                token = cur_conn["token"]
                api_url = f"{cur_conn['url']}/api/contents/{_encode_rel_path(rel)}"
                status, body = _jupyter_request(
                    api_url,
                    token,
                    method="PUT",
                    json_body={"type": "file", "format": "base64", "content": b64},
                )
            if status not in (200, 201):
                detail = redact_secrets(body.decode("utf-8", "replace")[:240], (token,))
                raise RuntimeError(f"Upload /{rel} failed ({status}): {detail}")
            if progress_cb is not None:
                progress_cb(float(total_size), float(total_size), f"Uploaded /{rel}")
        else:
            total_chunks = (total_size + chunk_bytes - 1) // chunk_bytes
            sent = 0
            for chunk_index in range(total_chunks):
                _check_cancelled(cancel_event)
                block = handle.read(chunk_bytes)
                jupyter_chunk = -1 if chunk_index == total_chunks - 1 else chunk_index + 1
                b64 = base64.b64encode(block).decode("ascii")
                payload = {
                    "type": "file",
                    "format": "base64",
                    "chunk": jupyter_chunk,
                    "content": b64,
                }
                token = cur_conn["token"]
                api_url = f"{cur_conn['url']}/api/contents/{_encode_rel_path(rel)}"
                status, body = _jupyter_request(
                    api_url,
                    token,
                    method="PUT",
                    json_body=payload,
                )
                if status in (401, 403) and conn_box is not None:
                    cur_conn = conn_box.refresh(token)
                    token = cur_conn["token"]
                    api_url = f"{cur_conn['url']}/api/contents/{_encode_rel_path(rel)}"
                    status, body = _jupyter_request(
                        api_url,
                        token,
                        method="PUT",
                        json_body=payload,
                    )
                if status not in (200, 201):
                    detail = redact_secrets(body.decode("utf-8", "replace")[:240], (token,))
                    raise RuntimeError(
                        f"Upload chunk {chunk_index + 1}/{total_chunks} failed ({status}): {detail}"
                    )
                sent += len(block)
                if progress_cb is not None:
                    progress_cb(
                        float(sent),
                        float(total_size),
                        f"Uploading /{rel} ({chunk_index + 1}/{total_chunks})",
                    )

    return {"ok": True, "remote_path": f"/{rel}", "bytes": total_size}


def upload_file(
    client: ColabUpstreamClient,
    runtime_name: str,
    local_path: str,
    remote_path: str,
    *,
    chunk_bytes: int = CHUNK_BYTES,
    progress_cb: Callable[[float, float | None, str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Upload a local file to Colab via Jupyter Contents API (4 MiB base64 chunks)."""
    src = Path(local_path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Local file not found: {src}")
    rel = normalize_remote_path(remote_path)
    box = _ConnBox(client, runtime_name)
    return _upload_file_with_conn(
        box.get(),
        src,
        rel,
        chunk_bytes=chunk_bytes,
        conn_box=box,
        progress_cb=progress_cb,
        cancel_event=cancel_event,
    )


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
    """Walk `src_root` with in-place `os.walk` pruning and reject escaping symlinks."""
    files: list[tuple[Path, str]] = []
    skipped = 0
    for root, dirnames, filenames in os.walk(src_root, topdown=True, followlinks=False):
        root_path = Path(root)
        rel_root = "" if root_path == src_root else root_path.relative_to(src_root).as_posix()

        kept_dirs: list[str] = []
        for dname in sorted(dirnames):
            rel_dir = f"{rel_root}/{dname}" if rel_root else dname
            if exclude_patterns and _should_exclude(rel_dir, exclude_patterns):
                skipped += 1
                continue
            cand_dir = root_path / dname
            if cand_dir.is_symlink():
                resolved_dir = cand_dir.resolve()
                try:
                    resolved_dir.relative_to(src_root)
                except ValueError as exc:
                    raise ValueError(
                        f"Refusing to upload symlink outside source root: {cand_dir}"
                    ) from exc
                continue
            kept_dirs.append(dname)
        dirnames[:] = kept_dirs

        for fname in sorted(filenames):
            rel_sub = f"{rel_root}/{fname}" if rel_root else fname
            if exclude_patterns and _should_exclude(rel_sub, exclude_patterns):
                skipped += 1
                continue
            item = root_path / fname
            if not item.is_file():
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
    use_default_excludes: bool | None = None,
    concurrency: int = 4,
    progress_cb: Callable[[float, float | None, str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Recursively upload a local directory tree to Colab via bounded concurrent Jupyter REST."""
    src_root = Path(local_path).expanduser().resolve()
    if not src_root.is_dir():
        raise FileNotFoundError(f"Local directory not found: {src_root}")
    rel_root = normalize_remote_path(remote_path)
    exclude_patterns = resolve_upload_excludes(exclude, use_default_excludes=use_default_excludes)
    file_items, files_skipped = _collect_directory_files(src_root, exclude_patterns)
    box = _ConnBox(client, runtime_name)

    # Pre-create all unique target directories sequentially to avoid concurrent mkdir races.
    cur_conn = _ensure_remote_dir(box.get(), rel_root, conn_box=box)
    created_dirs: set[str] = {rel_root}
    parent_dirs: set[str] = set()
    for _, rel_sub in file_items:
        parent = posixpath.dirname(f"{rel_root}/{rel_sub}")
        if parent and parent != "." and parent not in created_dirs:
            parent_dirs.add(parent)
    for parent in sorted(parent_dirs):
        _check_cancelled(cancel_event)
        cur_conn = _ensure_remote_dir(cur_conn, parent, conn_box=box)
        cur = ""
        for part in parent.split("/"):
            if not part:
                continue
            cur = f"{cur}/{part}" if cur else part
            created_dirs.add(cur)

    workers = max(1, min(8, int(concurrency)))
    done_lock = threading.Lock()
    done_files = 0
    total_files = len(file_items)

    def _upload_one(pair: tuple[Path, str]) -> int:
        nonlocal done_files
        _check_cancelled(cancel_event)
        resolved, rel_sub = pair
        res = _upload_file_with_conn(
            box.get(),
            resolved,
            f"{rel_root}/{rel_sub}",
            chunk_bytes=chunk_bytes,
            created_dirs=created_dirs,
            conn_box=box,
            cancel_event=cancel_event,
        )
        if progress_cb is not None:
            with done_lock:
                done_files += 1
                progress_cb(
                    float(done_files),
                    float(total_files),
                    f"Uploaded {rel_sub} ({done_files}/{total_files})",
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
    use_default_excludes: bool | None = None,
) -> tuple[Path, int, int, int]:
    """Pack a filtered local directory into a temporary `.tar.gz` archive.

    Returns `(archive_path, files_count, skipped_count, raw_bytes)`. Caller must unlink
    `archive_path` when done.
    """
    src_root = Path(local_path).expanduser().resolve()
    if not src_root.is_dir():
        raise FileNotFoundError(f"Local directory not found: {src_root}")
    exclude_patterns = resolve_upload_excludes(exclude, use_default_excludes=use_default_excludes)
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


def build_pack_tar_code(remote_src_path: str, remote_tar_path: str) -> str:
    """Generate Colab kernel code to pack a remote directory/file into a `.tar.gz` archive."""
    src_rel = normalize_remote_path(remote_src_path)
    tar_rel = normalize_remote_path(remote_tar_path)
    src_abs = f"/{src_rel}"
    tar_abs = f"/{tar_rel}"
    return (
        "import json, os, tarfile\n"
        f"_src = os.path.realpath({src_abs!r})\n"
        f"_tar = {tar_abs!r}\n"
        "if not os.path.exists(_src):\n"
        "    raise FileNotFoundError(f'Remote path not found: {_src}')\n"
        "_files = 0\n"
        "_raw_bytes = 0\n"
        "with tarfile.open(_tar, 'w:gz') as _tf:\n"
        "    if os.path.isfile(_src):\n"
        "        _raw_bytes = os.path.getsize(_src)\n"
        "        _files = 1\n"
        "        _tf.add(_src, arcname=os.path.basename(_src), recursive=False)\n"
        "    else:\n"
        "        for _root, _dirs, _names in os.walk(_src, topdown=True, followlinks=False):\n"
        "            _dirs.sort()\n"
        "            for _name in sorted(_names):\n"
        "                _full = os.path.join(_root, _name)\n"
        "                _resolved = os.path.realpath(_full)\n"
        "                if _resolved != _src and not _resolved.startswith(_src + os.sep):\n"
        "                    raise ValueError(f'Refusing symlink outside source root: {_full}')\n"
        "                if not os.path.isfile(_resolved):\n"
        "                    continue\n"
        "                _arc = os.path.relpath(_full, _src).replace(os.sep, '/')\n"
        "                _raw_bytes += os.path.getsize(_resolved)\n"
        "                _files += 1\n"
        "                _tf.add(_resolved, arcname=_arc, recursive=False)\n"
        "print(json.dumps({'files': _files, 'raw_bytes': _raw_bytes, "
        "'archive_bytes': os.path.getsize(_tar)}))\n"
    )


def unpack_tar_gz_safe(archive_path: Path, local_dest_dir: Path) -> int:
    """Safely extract a `.tar.gz` archive into `local_dest_dir` blocking links and traversal."""
    dest_root = local_dest_dir.resolve()
    dest_root.mkdir(parents=True, exist_ok=True)
    file_count = 0
    with tarfile.open(archive_path, "r:gz") as tf:
        members = tf.getmembers()
        for member in members:
            if member.issym() or member.islnk() or member.isdev() or member.isfifo():
                raise ValueError(f"Unsafe tar member type: {member.name}")
            if member.name.startswith(("/", "\\")) or ".." in Path(member.name).parts:
                raise ValueError(f"Tar path traversal blocked: {member.name}")
            target = (dest_root / member.name).resolve()
            try:
                target.relative_to(dest_root)
            except ValueError as exc:
                raise ValueError(f"Tar path traversal blocked: {member.name}") from exc
            if member.isfile():
                file_count += 1
        tf.extractall(dest_root, members=members)
    return file_count


def delete_remote_file(
    client: ColabUpstreamClient,
    runtime_name: str,
    remote_path: str,
    *,
    timeout_s: int = 30,
) -> bool:
    """Delete a remote file via Jupyter Contents REST API (ignores 404)."""
    rel = normalize_remote_path(remote_path)
    box = _ConnBox(client, runtime_name)
    cur_conn = box.get()
    token = cur_conn["token"]
    url = f"{cur_conn['url']}/api/contents/{_encode_rel_path(rel)}"
    status, body = _jupyter_request(url, token, method="DELETE", timeout_s=timeout_s)
    if status in (401, 403):
        cur_conn = box.refresh(token)
        token = cur_conn["token"]
        url = f"{cur_conn['url']}/api/contents/{_encode_rel_path(rel)}"
        status, body = _jupyter_request(url, token, method="DELETE", timeout_s=timeout_s)
    if status == 404:
        return False
    if status not in (200, 204):
        detail = redact_secrets(body.decode("utf-8", "replace")[:200], (token,))
        raise RuntimeError(f"DELETE /{rel} failed ({status}): {detail}")
    return True


def _download_file_with_conn(
    conn: dict[str, str],
    rel: str,
    dest: Path,
    *,
    chunk_bytes: int = DOWNLOAD_CHUNK_BYTES,
    retries: int = 3,
    _retry_delay_s: float = 0.5,
    conn_box: _ConnBox | None = None,
    progress_cb: Callable[[float, float | None, str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    cur_conn = conn_box.get() if conn_box is not None else conn
    encoded_rel = _encode_rel_path(rel)

    staging = dest.with_name(f".{dest.name}.{os.getpid()}.{secrets.token_hex(4)}.part")
    files_status = 0
    refreshed_auth = False
    attempts = max(1, int(retries))
    try:
        for attempt in range(attempts):
            _check_cancelled(cancel_event)
            token = cur_conn["token"]
            req = urllib.request.Request(
                f"{cur_conn['url']}/files/{encoded_rel}",
                headers=_jupyter_headers(token),
                method="GET",
            )
            try:
                with urllib.request.urlopen(req, timeout=600) as resp:
                    files_status = resp.status
                    if files_status == 200:
                        headers = getattr(resp, "headers", None) or {}
                        raw_cl = headers.get("Content-Length") or headers.get("content-length")
                        content_length = (
                            int(raw_cl) if raw_cl is not None and str(raw_cl).isdigit() else None
                        )
                        written = 0
                        with staging.open("wb") as out_handle:
                            while block := resp.read(chunk_bytes):
                                _check_cancelled(cancel_event)
                                out_handle.write(block)
                                written += len(block)
                                if progress_cb is not None and content_length is not None:
                                    progress_cb(
                                        float(written),
                                        float(content_length),
                                        f"Downloading /{rel}",
                                    )
                        if content_length is not None and written != content_length:
                            staging.unlink(missing_ok=True)
                            raise OSError(
                                f"Short download for /{rel}: got {written} bytes, "
                                f"Content-Length={content_length}"
                            )
                        os.replace(staging, dest)
                        return {
                            "ok": True,
                            "remote_path": f"/{rel}",
                            "local_path": str(dest),
                            "bytes": written,
                            "via": "files",
                        }
                    if files_status in (401, 403) and conn_box is not None and not refreshed_auth:
                        refreshed_auth = True
                        cur_conn = conn_box.refresh(token)
                        continue
                    if files_status in _RETRYABLE_HTTP_STATUS and attempt + 1 < attempts:
                        if _retry_delay_s > 0:
                            time.sleep(_retry_delay_s * (2**attempt))
                        continue
                    break
            except urllib.error.HTTPError as exc:
                files_status = exc.code
                if files_status in (401, 403) and conn_box is not None and not refreshed_auth:
                    refreshed_auth = True
                    cur_conn = conn_box.refresh(token)
                    continue
                if files_status in _RETRYABLE_HTTP_STATUS and attempt + 1 < attempts:
                    if _retry_delay_s > 0:
                        time.sleep(_retry_delay_s * (2**attempt))
                    continue
                break
            except RequestCancelledError:
                raise
            except (TimeoutError, OSError, http.client.HTTPException, urllib.error.URLError):
                if attempt + 1 < attempts:
                    if _retry_delay_s > 0:
                        time.sleep(_retry_delay_s * (2**attempt))
                    continue
                raise

        _check_cancelled(cancel_event)
        token = cur_conn["token"]
        status2, raw2 = _jupyter_request(
            f"{cur_conn['url']}/api/contents/{encoded_rel}?content=1",
            token,
            timeout_s=600,
        )
        if status2 in (401, 403) and conn_box is not None:
            cur_conn = conn_box.refresh(token)
            token = cur_conn["token"]
            status2, raw2 = _jupyter_request(
                f"{cur_conn['url']}/api/contents/{encoded_rel}?content=1",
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
    progress_cb: Callable[[float, float | None, str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Stream-download a file from Colab atomically via staging `.part` + `os.replace`."""
    rel = normalize_remote_path(remote_path)
    dest = Path(local_path).expanduser().resolve()
    box = _ConnBox(client, runtime_name)
    return _download_file_with_conn(
        box.get(),
        rel,
        dest,
        chunk_bytes=chunk_bytes,
        conn_box=box,
        progress_cb=progress_cb,
        cancel_event=cancel_event,
    )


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
    progress_cb: Callable[[float, float | None, str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Recursively download a remote Colab directory via bounded concurrent Jupyter REST."""
    rel_root = normalize_remote_path(remote_path)
    dest_root = Path(local_path).expanduser().resolve()
    dest_root.mkdir(parents=True, exist_ok=True)
    box = _ConnBox(client, runtime_name)

    pending_files: list[tuple[str, Path]] = []

    def _walk(cur_rel: str, cur_dest: Path) -> None:
        _check_cancelled(cancel_event)
        cur_conn = box.get()
        token = cur_conn["token"]
        status, body = _jupyter_request(
            f"{cur_conn['url']}/api/contents/{_encode_rel_path(cur_rel)}?content=1",
            token,
            timeout_s=60,
        )
        if status in (401, 403):
            cur_conn = box.refresh(token)
            token = cur_conn["token"]
            status, body = _jupyter_request(
                f"{cur_conn['url']}/api/contents/{_encode_rel_path(cur_rel)}?content=1",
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
    done_lock = threading.Lock()
    done_files = 0
    total_files = len(pending_files)

    def _dl_one(pair: tuple[str, Path]) -> int:
        nonlocal done_files
        _check_cancelled(cancel_event)
        child_rel, child_dest = pair
        res = _download_file_with_conn(
            box.get(),
            child_rel,
            child_dest,
            chunk_bytes=chunk_bytes,
            conn_box=box,
            cancel_event=cancel_event,
        )
        if progress_cb is not None:
            with done_lock:
                done_files += 1
                progress_cb(
                    float(done_files),
                    float(total_files),
                    f"Downloaded /{child_rel} ({done_files}/{total_files})",
                )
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


def _get_api_list(
    client: ColabUpstreamClient,
    runtime_name: str,
    path: str,
    *,
    timeout_s: int,
) -> list[dict[str, Any]]:
    """GET a Jupyter REST listing (`/api/kernels`, `/api/sessions`) with JWT refresh."""
    conn = client.get_connection_info(runtime_name)
    token = conn["token"]
    status, body = _jupyter_request(f"{conn['url']}{path}", token, timeout_s=timeout_s)
    if status in (401, 403):
        conn = _refresh_connection_info(client, runtime_name)
        token = conn["token"]
        status, body = _jupyter_request(f"{conn['url']}{path}", token, timeout_s=timeout_s)
    if status != 200:
        detail = redact_secrets(body.decode("utf-8", "replace")[:240], (token,))
        raise RuntimeError(f"GET {path} failed ({status}): {detail}")
    raw = json.loads(body.decode("utf-8"))
    return [item for item in raw if isinstance(item, dict)] if isinstance(raw, list) else []


def held_kernel_ids(client: ColabUpstreamClient, runtime_name: str) -> set[str]:
    """Return kernel IDs belonging to `hold_kernel` (`held-*`) job sessions."""
    return {
        str((item.get("kernel") or {}).get("id", ""))
        for item in _get_api_list(client, runtime_name, "/api/sessions", timeout_s=5)
        if str(item.get("name", "")).startswith(HELD_SESSION_PREFIX)
        and str((item.get("kernel") or {}).get("id", ""))
    }


def cleanup_idle_held_sessions(
    client: ColabUpstreamClient,
    runtime_name: str,
    *,
    timeout_s: int = 10,
) -> list[str]:
    """Best-effort DELETE for idle `held-*` sessions so finished jobs don't linger in RAM."""
    sessions = _get_api_list(client, runtime_name, "/api/sessions", timeout_s=5)
    deleted: list[str] = []
    conn: dict[str, str] | None = None
    for item in sessions:
        if not str(item.get("name", "")).startswith(HELD_SESSION_PREFIX):
            continue
        kernel = item.get("kernel") or {}
        if not isinstance(kernel, dict):
            continue
        if str(kernel.get("execution_state", "")).lower() != "idle":
            continue
        sid = str(item.get("id", "")).strip()
        if not sid:
            continue
        if conn is None:
            conn = client.get_connection_info(runtime_name)
        encoded = urllib.parse.quote(sid, safe="")
        try:
            status, _body = _jupyter_request(
                f"{conn['url']}/api/sessions/{encoded}",
                conn["token"],
                method="DELETE",
                timeout_s=timeout_s,
                retries=1,
            )
            if status in (401, 403):
                conn = _refresh_connection_info(client, runtime_name)
                status, _body = _jupyter_request(
                    f"{conn['url']}/api/sessions/{encoded}",
                    conn["token"],
                    method="DELETE",
                    timeout_s=timeout_s,
                    retries=1,
                )
            if status in (200, 202, 204):
                deleted.append(sid)
        except Exception:
            continue
    return deleted


def list_kernels(
    client: ColabUpstreamClient,
    runtime_name: str,
    *,
    timeout_s: int = 15,
) -> list[dict[str, Any]]:
    """Query active Jupyter kernels without blocking on Python kernel execution."""
    out: list[dict[str, Any]] = []
    for item in _get_api_list(client, runtime_name, "/api/kernels", timeout_s=timeout_s):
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
    if status in (401, 403):
        info = _refresh_connection_info(client, runtime_name)
        token = info["token"]
        status, body = _jupyter_request(f"{info['url']}/api/kernels", token, timeout_s=15)
    if status != 200:
        detail = redact_secrets(body.decode("utf-8", "replace")[:240], (token,))
        raise RuntimeError(f"GET /api/kernels failed ({status}): {detail}")
    raw = json.loads(body.decode("utf-8"))
    held = held_kernel_ids(client, runtime_name)
    kernels = [
        item
        for item in (raw if isinstance(raw, list) else [])
        if isinstance(item, dict) and str(item.get("id", "")) not in held
    ]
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
    info, kid = _resolve_target_kernel(client, runtime_name, kernel_id=kernel_id, prefer_busy=True)
    token = info["token"]
    status, body = _jupyter_request(
        f"{info['url']}/api/kernels/{urllib.parse.quote(kid, safe='')}/interrupt",
        token,
        method="POST",
        timeout_s=timeout_s,
        retries=2,
    )
    if status in (401, 403):
        info = _refresh_connection_info(client, runtime_name)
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
    info, kid = _resolve_target_kernel(client, runtime_name, kernel_id=kernel_id, prefer_busy=False)
    token = info["token"]
    status, body = _jupyter_request(
        f"{info['url']}/api/kernels/{urllib.parse.quote(kid, safe='')}/restart",
        token,
        method="POST",
        timeout_s=timeout_s,
        retries=1,
    )
    if status in (401, 403):
        info = _refresh_connection_info(client, runtime_name)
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
