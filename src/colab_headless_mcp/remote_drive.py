"""Lightweight Google Drive v3 REST API client for headless Google Colab runtimes.

Deployed automatically to Colab's ``site-packages/colab_drive.py`` by ``connect_drive``.
Reads short-lived OAuth access tokens dynamically from ``/dev/shm/.colab_drive_token.json``
(refreshed out-of-band by the local MCP server/daemon; zero ``refresh_token`` or external CLIs).

Usage inside Colab Python scripts::

    import colab_drive

    print(colab_drive.about())
    files = colab_drive.ls("datasets/train", suffix=".parquet")
    data = colab_drive.read_bytes("datasets/manifest.json")
    colab_drive.download("datasets/train/part0.parquet", "/tmp/work/part0.parquet")
    colab_drive.download_dir("datasets/train", "/tmp/work/train", suffix=".parquet", recursive=True)
    colab_drive.upload("/tmp/work/model.pt", "runs/exp01")
    colab_drive.upload_dir("/tmp/work/bundle", "runs/exp01/bundle", verify_md5=True)
    colab_drive.delete("runs/old/archive.tar.gz")

Usage from shell / detached job ``post_command`` hooks::

    python -m colab_drive upload "$COLAB_JOB_LOG" runs/exp01
    python -m colab_drive upload-dir /tmp/work/bundle runs/exp01/bundle --verify-md5
    python -m colab_drive download datasets/data.tar.gz /tmp/work/data.tar.gz
    python -m colab_drive cat datasets/manifest.json
    python -m colab_drive rm runs/old/archive.tar.gz --missing-ok
"""

from __future__ import annotations

import argparse
import concurrent.futures
import fnmatch
import hashlib
import json
import os
import random
import re
import secrets
import sys
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

try:
    import requests as _requests
except ImportError:  # pragma: no cover
    _requests = None

DEFAULT_TOKEN_PATH = Path("/dev/shm/.colab_drive_token.json")
TOKEN_PATH_ENV = "COLAB_DRIVE_TOKEN_PATH"
TOKEN_JSON_ENV = "COLAB_DRIVE_TOKEN_JSON"

API_ABOUT = "https://www.googleapis.com/drive/v3/about"
API_FILES = "https://www.googleapis.com/drive/v3/files"
API_UPLOAD = "https://www.googleapis.com/upload/drive/v3/files"

FOLDER_MIME = "application/vnd.google-apps.folder"
FILE_FIELDS = "id,name,size,mimeType,md5Checksum,modifiedTime"
DEFAULT_MAX_MB_S = 25.0
DEFAULT_UPLOAD_CHUNK_MB = 16
DOWNLOAD_CHUNK_BYTES = 1024 * 1024
RETRYABLE_STATUSES: frozenset[int] = frozenset({401, 429, 500, 502, 503, 504})
MAX_AUTH_RETRIES = 8

_RANGE_END_RE = re.compile(r"bytes=\d+-(\d+)", re.IGNORECASE)

_CACHE_LOCK = threading.Lock()
_FOLDER_CACHE: dict[str, str] = {}
_FOLDER_STEP_LOCKS_GUARD = threading.Lock()
_FOLDER_STEP_LOCKS: dict[str, threading.Lock] = {}
_THREAD_LOCAL = threading.local()


def _http() -> Any:
    if _requests is None:  # pragma: no cover
        raise RuntimeError(
            "The 'requests' library is required for colab_drive (pre-installed on Google Colab)."
        )
    return _requests


def _get_transport() -> Any:
    """Return a thread-local `requests.Session` when available (or mock transport directly)."""
    http = _http()
    if not hasattr(http, "Session"):
        return http
    http_id = id(http)
    sessions = getattr(_THREAD_LOCAL, "sessions", None)
    if sessions is None:
        sessions = {}
        _THREAD_LOCAL.sessions = sessions
    sess = sessions.get(http_id)
    if sess is None:
        sess = http.Session()
        sessions.clear()
        sessions[http_id] = sess
    return sess


def _sleep(seconds: float) -> None:
    if seconds > 0:
        time.sleep(seconds)


def _folder_step_lock(step_key: str) -> threading.Lock:
    with _FOLDER_STEP_LOCKS_GUARD:
        lock = _FOLDER_STEP_LOCKS.get(step_key)
        if lock is None:
            lock = threading.Lock()
            _FOLDER_STEP_LOCKS[step_key] = lock
        return lock


def _validate_remote_entry_name(name: str) -> str:
    if not name or "/" in name or "\\" in name or name in (".", "..") or "\x00" in name:
        raise ValueError(f"Unsafe Drive entry name: {name!r}")
    return name


def _file_md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as fp:
        while chunk := fp.read(DOWNLOAD_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def _matches_local_file(
    dst: Path,
    item: dict[str, Any],
    *,
    verify_md5: bool = False,
) -> bool:
    if not dst.is_file():
        return False
    expected_size = int(item["size"]) if item.get("size") is not None else None
    if expected_size is None or dst.stat().st_size != expected_size:
        return False
    if verify_md5:
        remote_md5 = str(item.get("md5Checksum", "")).strip().lower()
        if remote_md5 and _file_md5(dst) != remote_md5:
            return False
    return True


def _parse_range_next_offset(range_header: str | None) -> int | None:
    if not range_header:
        return None
    match = _RANGE_END_RE.search(range_header)
    if not match:
        return None
    return int(match.group(1)) + 1


def clear_cache() -> None:
    """Clear the in-process folder path -> Drive folder ID cache."""
    with _CACHE_LOCK:
        _FOLDER_CACHE.clear()


def get_token_path() -> Path:
    """Return the active RAM-only token JSON path."""
    override = os.environ.get(TOKEN_PATH_ENV, "").strip()
    return Path(override) if override else DEFAULT_TOKEN_PATH


def token_info() -> dict[str, Any]:
    """Dynamically load the current short-lived token payload from `/dev/shm` or env fallback."""
    path = get_token_path()
    raw_text = ""
    if path.is_file():
        raw_text = path.read_text(encoding="utf-8")
    else:
        raw_text = os.environ.get(TOKEN_JSON_ENV, "").strip()
    if not raw_text:
        raise RuntimeError(
            f"Drive token file not found at {path}. Call connect_drive on this runtime first."
        )
    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Malformed Drive token JSON at {path}") from exc
    if not isinstance(data, dict) or not str(data.get("access_token", "")).strip():
        raise RuntimeError(f"No OAuth access_token found in {path}")
    return data


def get_token() -> str:
    """Read the latest short-lived OAuth access_token from `/dev/shm`."""
    return str(token_info()["access_token"]).strip()


def _root_context() -> tuple[str, str]:
    info = token_info()
    root_id = str(info.get("root_folder_id", "")).strip()
    team_drive = str(info.get("team_drive", "")).strip()
    return (root_id or team_drive or "root"), team_drive


def _auth_headers(extra: dict[str, str] | None = None) -> dict[str, str]:
    headers = {"Authorization": f"Bearer {get_token()}"}
    if extra:
        headers.update(extra)
    return headers


def _retry_delay(
    attempt: int,
    response: Any | None = None,
    *,
    status_code: int | None = None,
) -> float:
    if response is not None:
        raw_after = response.headers.get("Retry-After") if hasattr(response, "headers") else None
        if raw_after is not None:
            try:
                val = float(str(raw_after).strip())
                if val > 0:
                    return min(60.0, val)
            except ValueError:
                pass
    code = status_code if status_code is not None else getattr(response, "status_code", None)
    if code == 401:
        # Spread 401 retries past the local daemon's 60s busy-kernel retry window.
        return float(min(20.0, 2.0 * (attempt + 1)) * random.uniform(0.75, 1.0))
    return float(min(30.0, 2**attempt) * random.uniform(0.5, 1.0))


def _request(
    method: str,
    url: str,
    *,
    params: dict[str, Any] | None = None,
    json_body: dict[str, Any] | None = None,
    data: Any = None,
    extra_headers: dict[str, str] | None = None,
    stream: bool = False,
    timeout: float = 120.0,
    retries: int = 6,
    ok_statuses: tuple[int, ...] = (200, 201, 204, 308),
) -> Any:
    """Execute a Drive API request with session reuse, fresh token reads, and jittered backoff."""
    http = _http()
    transport = _get_transport()
    req_exc_type = getattr(http, "RequestException", OSError)
    last_exc: Exception | None = None
    max_attempts = max(1, retries)
    auth_retries = 0
    attempt = 0

    while attempt < max_attempts:
        headers = _auth_headers(extra_headers)
        try:
            resp = transport.request(
                method,
                url,
                params=params,
                json=json_body,
                data=data,
                headers=headers,
                stream=stream,
                timeout=timeout,
            )
        except (OSError, TimeoutError, req_exc_type) as exc:
            last_exc = exc
            if attempt + 1 >= max_attempts:
                raise
            _sleep(_retry_delay(attempt))
            attempt += 1
            continue

        if resp.status_code in ok_statuses:
            return resp

        if resp.status_code == 401 and auth_retries < MAX_AUTH_RETRIES:
            delay = _retry_delay(auth_retries, resp, status_code=401)
            auth_retries += 1
            if hasattr(resp, "close"):
                resp.close()
            _sleep(delay)
            continue

        if resp.status_code in RETRYABLE_STATUSES and attempt + 1 < max_attempts:
            delay = _retry_delay(attempt, resp)
            if hasattr(resp, "close"):
                resp.close()
            _sleep(delay)
            attempt += 1
            continue

        resp.raise_for_status()

    if last_exc is not None:
        raise last_exc
    raise RuntimeError(f"Drive API request failed after {retries} attempts: {method} {url}")


def _list_params(team_drive: str) -> dict[str, Any]:
    if not team_drive:
        return {}
    return {
        "supportsAllDrives": "true",
        "includeItemsFromAllDrives": "true",
        "corpora": "drive",
        "driveId": team_drive,
    }


def _find_child(
    parent_id: str,
    name: str,
    *,
    is_folder: bool | None = None,
    team_drive: str = "",
) -> dict[str, Any] | None:
    safe_name = name.replace("\\", "\\\\").replace("'", "\\'")
    query = f"'{parent_id}' in parents and name = '{safe_name}' and trashed = false"
    if is_folder is True:
        query += f" and mimeType = '{FOLDER_MIME}'"
    elif is_folder is False:
        query += f" and mimeType != '{FOLDER_MIME}'"
    params: dict[str, Any] = {
        "q": query,
        "fields": f"files({FILE_FIELDS})",
        "orderBy": "modifiedTime desc",
        "pageSize": 10,
        **_list_params(team_drive),
    }
    resp = _request("GET", API_FILES, params=params)
    files = resp.json().get("files", [])
    return files[0] if files else None


def _resolve_folder(path_str: str, *, create: bool = False) -> str:
    root_id, team_drive = _root_context()
    norm = path_str.strip("/")
    cache_prefix = f"{root_id}:"
    if not norm:
        return root_id

    cache_key = f"{cache_prefix}{norm}"
    with _CACHE_LOCK:
        cached = _FOLDER_CACHE.get(cache_key)
    if cached is not None:
        return cached

    cur_id = root_id
    acc = ""
    for part in (p for p in norm.split("/") if p):
        acc = f"{acc}/{part}" if acc else part
        step_key = f"{cache_prefix}{acc}"
        with _CACHE_LOCK:
            step_cached = _FOLDER_CACHE.get(step_key)
        if step_cached is not None:
            cur_id = step_cached
            continue

        # Serialize lookup/creation per path segment to prevent duplicate Drive folders.
        with _folder_step_lock(step_key):
            with _CACHE_LOCK:
                step_cached = _FOLDER_CACHE.get(step_key)
            if step_cached is not None:
                cur_id = step_cached
                continue

            found = _find_child(cur_id, part, is_folder=True, team_drive=team_drive)
            if found is None:
                if not create:
                    raise FileNotFoundError(f"Drive folder not found: {acc}")
                create_params: dict[str, Any] = {"fields": "id"}
                if team_drive:
                    create_params["supportsAllDrives"] = "true"
                resp = _request(
                    "POST",
                    API_FILES,
                    params=create_params,
                    json_body={"name": part, "mimeType": FOLDER_MIME, "parents": [cur_id]},
                )
                cur_id = str(resp.json()["id"])
            else:
                cur_id = str(found["id"])
            with _CACHE_LOCK:
                _FOLDER_CACHE[step_key] = cur_id

    return cur_id


def _resolve_entry(path_str: str, *, is_folder: bool | None = None) -> dict[str, Any] | None:
    root_id, team_drive = _root_context()
    norm = path_str.strip("/")
    if not norm:
        if is_folder is False:
            return None
        return {"id": root_id, "name": "", "mimeType": FOLDER_MIME}
    parent, name = norm.rsplit("/", 1) if "/" in norm else ("", norm)
    try:
        pid = _resolve_folder(parent, create=False)
    except FileNotFoundError:
        return None
    return _find_child(pid, name, is_folder=is_folder, team_drive=team_drive)


def _format_gib(raw_bytes: str | int | None) -> str:
    if raw_bytes is None or str(raw_bytes).strip() == "":
        return "unknown"
    gib = int(raw_bytes) / (1024**3)
    return f"{gib:.2f} GiB"


def format_quota(about_data: dict[str, Any]) -> str:
    """Format a Drive v3 `/about?fields=storageQuota` payload as a concise summary line."""
    quota = about_data.get("storageQuota")
    if not isinstance(quota, dict):
        return json.dumps(about_data, ensure_ascii=False)
    usage = quota.get("usage")
    limit = quota.get("limit")
    if limit is not None and str(limit).strip():
        free = max(0, int(limit) - int(usage or 0))
        return f"Used: {_format_gib(usage)} / {_format_gib(limit)} (Free: {_format_gib(free)})"
    return f"Used: {_format_gib(usage)} (Unlimited)"


def about() -> dict[str, Any]:
    """Query Google Drive storage quota via ``GET /drive/v3/about?fields=storageQuota``."""
    resp = _request("GET", API_ABOUT, params={"fields": "storageQuota"})
    data = resp.json()
    return data if isinstance(data, dict) else {"raw": data}


def mkdir(path: str) -> str:
    """Create (or reuse) a nested Drive folder path and return its folder ID."""
    return _resolve_folder(path, create=True)


def exists(path: str) -> bool:
    """Return True if a file or folder exists at `path` in Google Drive."""
    return _resolve_entry(path, is_folder=None) is not None


def delete(
    remote_path: str,
    *,
    permanent: bool = False,
    missing_ok: bool = False,
) -> bool:
    """Trash (default) or permanently delete a file or folder in Google Drive."""
    _, team_drive = _root_context()
    meta = _resolve_entry(remote_path, is_folder=None)
    if meta is None:
        if missing_ok:
            return False
        raise FileNotFoundError(f"Drive path not found: {remote_path}")

    entry_id = str(meta["id"])
    params: dict[str, Any] = {}
    if team_drive:
        params["supportsAllDrives"] = "true"
    if permanent:
        _request("DELETE", f"{API_FILES}/{entry_id}", params=params or None)
    else:
        _request(
            "PATCH",
            f"{API_FILES}/{entry_id}",
            params=params or None,
            json_body={"trashed": True},
        )
    if meta.get("mimeType") == FOLDER_MIME:
        clear_cache()
    return True


def ls(
    path: str = "",
    suffix: str = "",
    *,
    include_folders: bool = False,
) -> list[dict[str, Any]]:
    """List files (and optionally folders) inside a Drive directory, sorted by name."""
    _, team_drive = _root_context()
    pid = _resolve_folder(path, create=False)
    query = f"'{pid}' in parents and trashed = false"
    if not include_folders:
        query += f" and mimeType != '{FOLDER_MIME}'"

    entries: list[dict[str, Any]] = []
    page_token: str | None = None
    while True:
        params: dict[str, Any] = {
            "q": query,
            "fields": f"nextPageToken, files({FILE_FIELDS})",
            "pageSize": 1000,
            **_list_params(team_drive),
        }
        if page_token:
            params["pageToken"] = page_token
        resp = _request("GET", API_FILES, params=params)
        payload = resp.json()
        for item in payload.get("files", []):
            name = str(item.get("name", ""))
            is_dir = item.get("mimeType") == FOLDER_MIME
            if not suffix or is_dir or name.endswith(suffix):
                entries.append(item)
        page_token = payload.get("nextPageToken")
        if not page_token:
            break

    entries.sort(key=lambda item: str(item.get("name", "")))
    return entries


def _download_bytes_stream(
    file_id: str,
    write_fn: Any,
    *,
    expected_size: int | None = None,
    max_mb_s: float = DEFAULT_MAX_MB_S,
    team_drive: str = "",
    retries: int = 6,
    label: str = "",
) -> int:
    rate_bps = max_mb_s * 1024 * 1024 if max_mb_s > 0 else 0.0
    params: dict[str, Any] = {"alt": "media"}
    if team_drive:
        params["supportsAllDrives"] = "true"

    http = _http()
    transport = _get_transport()
    req_exc_type = getattr(http, "RequestException", OSError)
    max_attempts = max(1, retries)
    auth_retries = 0
    attempt = 0

    while attempt < max_attempts:
        try:
            t0 = time.monotonic()
            written = 0
            resp = transport.get(
                f"{API_FILES}/{file_id}",
                params=params,
                headers=_auth_headers(),
                stream=True,
                timeout=120,
            )
            try:
                if resp.status_code == 401 and auth_retries < MAX_AUTH_RETRIES:
                    delay = _retry_delay(auth_retries, resp, status_code=401)
                    auth_retries += 1
                    _sleep(delay)
                    continue
                if resp.status_code in RETRYABLE_STATUSES and attempt + 1 < max_attempts:
                    delay = _retry_delay(attempt, resp)
                    _sleep(delay)
                    attempt += 1
                    continue
                resp.raise_for_status()
                raw_cl = resp.headers.get("Content-Length") if hasattr(resp, "headers") else None
                content_length = (
                    int(raw_cl) if raw_cl is not None and str(raw_cl).isdigit() else None
                )
                with write_fn() as fp:
                    for chunk in resp.iter_content(chunk_size=DOWNLOAD_CHUNK_BYTES):
                        if not chunk:
                            continue
                        fp.write(chunk)
                        written += len(chunk)
                        if rate_bps > 0:
                            need_t = written / rate_bps
                            dt_s = time.monotonic() - t0
                            if need_t > dt_s:
                                _sleep(need_t - dt_s)
            finally:
                if hasattr(resp, "close"):
                    resp.close()

            target_label = label or file_id
            if content_length is not None and written != content_length:
                raise OSError(
                    f"Short download for {target_label}: got {written} bytes, "
                    f"Content-Length={content_length}"
                )
            if expected_size is not None and written != expected_size:
                raise OSError(
                    f"Short download for {target_label}: got {written} bytes, "
                    f"expected {expected_size}"
                )
            return written
        except (OSError, TimeoutError, req_exc_type):
            if attempt + 1 >= max_attempts:
                raise
            _sleep(_retry_delay(attempt))
            attempt += 1

    raise RuntimeError(f"Download failed after {retries} attempts: {file_id}")


def _download_file_id(
    file_id: str,
    dst: Path,
    *,
    expected_size: int | None = None,
    max_mb_s: float = DEFAULT_MAX_MB_S,
    team_drive: str = "",
    retries: int = 6,
) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.{secrets.token_hex(4)}.part")
    try:
        _download_bytes_stream(
            file_id,
            lambda: tmp.open("wb"),
            expected_size=expected_size,
            max_mb_s=max_mb_s,
            team_drive=team_drive,
            retries=retries,
            label=dst.name,
        )
        os.replace(tmp, dst)
        return dst
    finally:
        tmp.unlink(missing_ok=True)


def read_bytes(
    remote_path: str,
    *,
    max_mb_s: float = DEFAULT_MAX_MB_S,
) -> bytes:
    """Download a Drive file directly into memory and verify size/Content-Length."""
    import contextlib
    import io

    _, team_drive = _root_context()
    meta = _resolve_entry(remote_path, is_folder=False)
    if meta is None:
        raise FileNotFoundError(f"Drive file not found: {remote_path}")
    expected_size = int(meta["size"]) if meta.get("size") is not None else None
    holder: dict[str, bytes] = {}

    @contextlib.contextmanager
    def _open_buf() -> Any:
        buf = io.BytesIO()
        try:
            yield buf
        finally:
            holder["data"] = buf.getvalue()

    _download_bytes_stream(
        str(meta["id"]),
        _open_buf,
        expected_size=expected_size,
        max_mb_s=max_mb_s,
        team_drive=team_drive,
        label=remote_path,
    )
    return holder["data"]


def download(
    remote_path: str,
    local_path: str | Path,
    *,
    max_mb_s: float = DEFAULT_MAX_MB_S,
    overwrite: bool = True,
    verify_md5: bool = False,
) -> Path:
    """Download a single Drive file atomically via ``.part`` with size check and rate limiting."""
    _, team_drive = _root_context()
    meta = _resolve_entry(remote_path, is_folder=False)
    if meta is None:
        raise FileNotFoundError(f"Drive file not found: {remote_path}")
    dst = Path(local_path)
    if dst.is_dir():
        dst = dst / str(meta["name"])
    expected_size = int(meta["size"]) if meta.get("size") is not None else None
    if not overwrite and _matches_local_file(dst, meta, verify_md5=verify_md5):
        return dst
    return _download_file_id(
        str(meta["id"]),
        dst,
        expected_size=expected_size,
        max_mb_s=max_mb_s,
        team_drive=team_drive,
    )


def download_dir(
    remote_dir: str,
    local_dir: str | Path,
    *,
    suffix: str = "",
    max_mb_s: float = DEFAULT_MAX_MB_S,
    workers: int = 1,
    skip_existing: bool = True,
    recursive: bool = False,
    verify_md5: bool = False,
) -> list[Path]:
    """Download matching files from a Drive directory with optional recursion & MD5 check."""
    _, team_drive = _root_context()
    target_dir = Path(local_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    tasks: list[tuple[dict[str, Any], Path]] = []

    def _collect(cur_remote: str, cur_local: Path) -> None:
        cur_local.mkdir(parents=True, exist_ok=True)
        items = ls(cur_remote, suffix=suffix, include_folders=recursive)
        for item in items:
            name = _validate_remote_entry_name(str(item.get("name", "")))
            if item.get("mimeType") == FOLDER_MIME:
                if recursive:
                    next_remote = f"{cur_remote.rstrip('/')}/{name}" if cur_remote else name
                    _collect(next_remote, cur_local / name)
            else:
                tasks.append((item, cur_local / name))

    _collect(remote_dir, target_dir)
    worker_count = max(1, int(workers))
    per_worker_rate = (max_mb_s / worker_count) if max_mb_s > 0 else 0.0

    def _fetch_one(pair: tuple[dict[str, Any], Path]) -> Path:
        item, dst = pair
        expected_size = int(item["size"]) if item.get("size") is not None else None
        if skip_existing and _matches_local_file(dst, item, verify_md5=verify_md5):
            return dst
        return _download_file_id(
            str(item["id"]),
            dst,
            expected_size=expected_size,
            max_mb_s=per_worker_rate,
            team_drive=team_drive,
        )

    if worker_count == 1 or len(tasks) <= 1:
        return [_fetch_one(pair) for pair in tasks]

    with concurrent.futures.ThreadPoolExecutor(max_workers=worker_count) as pool:
        futures = [pool.submit(_fetch_one, pair) for pair in tasks]
        return [fut.result() for fut in futures]


def _start_resumable_session(
    pid: str,
    name: str,
    size: int,
    *,
    existing_id: str | None,
    team_drive: str,
) -> str:
    params: dict[str, Any] = {"uploadType": "resumable"}
    if team_drive:
        params["supportsAllDrives"] = "true"
    if existing_id is not None:
        init_url = f"{API_UPLOAD}/{existing_id}"
        method = "PATCH"
        meta: dict[str, Any] = {"name": name}
    else:
        init_url = API_UPLOAD
        method = "POST"
        meta = {"name": name, "parents": [pid]}

    resp = _request(
        method,
        init_url,
        params=params,
        json_body=meta,
        extra_headers={
            "X-Upload-Content-Type": "application/octet-stream",
            "X-Upload-Content-Length": str(size),
        },
        ok_statuses=(200, 201),
    )
    location = resp.headers.get("Location")
    if not location:
        raise RuntimeError(f"Resumable upload initiation returned no Location header for {name}")
    return str(location)


def _query_resumable_offset(
    transport: Any,
    upload_url: str,
    total_size: int,
    req_exc_type: Any,
) -> tuple[str, Any]:
    """Query Google Drive resumable upload status via `Content-Range: bytes */<size>`."""
    try:
        resp = transport.put(
            upload_url,
            headers=_auth_headers(
                {
                    "Content-Length": "0",
                    "Content-Range": f"bytes */{total_size}",
                }
            ),
            data=b"",
            timeout=60,
        )
    except (OSError, TimeoutError, req_exc_type):
        return "unknown", None
    if resp.status_code in (200, 201):
        return "done", str(resp.json()["id"])
    if resp.status_code == 308:
        next_off = _parse_range_next_offset(
            resp.headers.get("Range") if hasattr(resp, "headers") else None
        )
        return "offset", (next_off if next_off is not None else 0)
    if resp.status_code in (404, 410):
        return "restart", None
    return "unknown", None


def upload(
    local_path: str | Path,
    remote_dir: str,
    remote_name: str | None = None,
    *,
    chunk_mb: int = DEFAULT_UPLOAD_CHUNK_MB,
    max_mb_s: float = DEFAULT_MAX_MB_S,
) -> str:
    """Upload a local file via Drive v3 resumable upload (16 MiB chunks, overwrite-or-create)."""
    src = Path(local_path)
    if not src.is_file():
        raise FileNotFoundError(f"Local file not found: {src}")

    _, team_drive = _root_context()
    name = remote_name or src.name
    pid = _resolve_folder(remote_dir, create=True)
    existing = _find_child(pid, name, is_folder=False, team_drive=team_drive)
    existing_id = str(existing["id"]) if existing is not None else None
    size = src.stat().st_size

    # Google resumable upload requires chunk sizes to be multiples of 256 KiB.
    chunk_bytes = max(1, int(chunk_mb)) * 1024 * 1024
    rate_bps = max_mb_s * 1024 * 1024 if max_mb_s > 0 else 0.0
    http = _http()
    transport = _get_transport()
    req_exc_type = getattr(http, "RequestException", OSError)

    for session_attempt in range(3):
        upload_url = _start_resumable_session(
            pid,
            name,
            size,
            existing_id=existing_id,
            team_drive=team_drive,
        )
        t0 = time.monotonic()
        sent_total = 0
        offset = 0
        restart_session = False

        with src.open("rb") as fp:
            while offset < size or size == 0:
                fp.seek(offset)
                data = fp.read(chunk_bytes) if size > 0 else b""
                n = len(data)
                end = offset + n - 1
                chunk_headers = (
                    {
                        "Content-Length": str(n),
                        "Content-Range": f"bytes {offset}-{end}/{size}",
                    }
                    if size > 0
                    else {"Content-Length": "0"}
                )
                chunk_done = False
                next_offset = offset + n
                auth_retries = 0
                attempt = 0

                while attempt < 6:
                    hdrs = _auth_headers(chunk_headers)
                    try:
                        resp = transport.put(upload_url, headers=hdrs, data=data, timeout=180)
                    except (OSError, TimeoutError, req_exc_type):
                        if attempt >= 5:
                            raise
                        _sleep(_retry_delay(attempt))
                        state, val = _query_resumable_offset(
                            transport, upload_url, size, req_exc_type
                        )
                        if state == "done":
                            return str(val)
                        if state == "restart":
                            restart_session = True
                            break
                        if state == "offset":
                            next_offset = int(val)
                            if next_offset > offset:
                                chunk_done = True
                                break
                        attempt += 1
                        continue

                    if resp.status_code in (200, 201):
                        return str(resp.json()["id"])
                    if resp.status_code == 308:
                        parsed = _parse_range_next_offset(
                            resp.headers.get("Range") if hasattr(resp, "headers") else None
                        )
                        if parsed is not None:
                            next_offset = parsed
                        chunk_done = True
                        break
                    if resp.status_code in (404, 410) and session_attempt < 2:
                        restart_session = True
                        break
                    if resp.status_code == 401 and auth_retries < MAX_AUTH_RETRIES:
                        _sleep(_retry_delay(auth_retries, resp, status_code=401))
                        auth_retries += 1
                        continue
                    if resp.status_code in RETRYABLE_STATUSES and attempt < 5:
                        _sleep(_retry_delay(attempt, resp))
                        if resp.status_code >= 500:
                            state, val = _query_resumable_offset(
                                transport, upload_url, size, req_exc_type
                            )
                            if state == "done":
                                return str(val)
                            if state == "restart":
                                restart_session = True
                                break
                            if state == "offset":
                                next_offset = int(val)
                                if next_offset > offset:
                                    chunk_done = True
                                    break
                        attempt += 1
                        continue
                    resp.raise_for_status()

                if restart_session:
                    break
                if not chunk_done:
                    raise RuntimeError(f"Upload chunk did not complete at offset {offset}: {src}")

                delta = max(0, next_offset - offset)
                offset = next_offset
                sent_total += delta
                if rate_bps > 0 and sent_total > 0:
                    need_t = sent_total / rate_bps
                    dt_s = time.monotonic() - t0
                    if need_t > dt_s:
                        _sleep(need_t - dt_s)
                if size == 0:
                    break

        if restart_session:
            _sleep(_retry_delay(session_attempt))
            continue

    raise RuntimeError(f"Upload did not finalize: {src}")


def _should_exclude_rel(rel_posix: str, patterns: Sequence[str]) -> bool:
    parts = rel_posix.split("/")
    for pattern in patterns:
        if not pattern:
            continue
        if fnmatch.fnmatch(rel_posix, pattern) or any(
            fnmatch.fnmatch(part, pattern) for part in parts
        ):
            return True
    return False


def upload_dir(
    local_dir: str | Path,
    remote_dir: str,
    *,
    recursive: bool = True,
    suffix: str = "",
    exclude: Sequence[str] | None = None,
    max_mb_s: float = DEFAULT_MAX_MB_S,
    workers: int = 1,
    skip_existing: bool = False,
    verify_md5: bool = False,
    chunk_mb: int = DEFAULT_UPLOAD_CHUNK_MB,
) -> list[str]:
    """Upload a local directory tree to Google Drive with optional skip_existing & MD5 check."""
    src_root = Path(local_dir).resolve()
    if not src_root.is_dir():
        raise FileNotFoundError(f"Local directory not found: {src_root}")

    exclude_patterns = tuple(exclude or ())
    files: list[tuple[Path, str]] = []
    for root, dirnames, filenames in os.walk(src_root, topdown=True, followlinks=False):
        root_path = Path(root)
        rel_root = "" if root_path == src_root else root_path.relative_to(src_root).as_posix()
        if not recursive:
            dirnames[:] = []
        else:
            dirnames[:] = sorted(
                d
                for d in dirnames
                if not exclude_patterns
                or not _should_exclude_rel(f"{rel_root}/{d}" if rel_root else d, exclude_patterns)
            )
        for fname in sorted(filenames):
            if suffix and not fname.endswith(suffix):
                continue
            rel_sub = f"{rel_root}/{fname}" if rel_root else fname
            if exclude_patterns and _should_exclude_rel(rel_sub, exclude_patterns):
                continue
            candidate = root_path / fname
            resolved = candidate.resolve()
            try:
                resolved.relative_to(src_root)
            except ValueError as exc:
                raise ValueError(
                    f"Refusing to upload symlink outside source root: {candidate}"
                ) from exc
            files.append((resolved, rel_sub))

    # Pre-create target folders and optionally snapshot remote entries for skip_existing.
    remote_base = remote_dir.strip("/")
    remote_dirs: set[str] = {remote_base}
    for _, rel_sub in files:
        parent_sub = os.path.dirname(rel_sub).replace("\\", "/")
        if parent_sub:
            remote_dirs.add(f"{remote_base}/{parent_sub}" if remote_base else parent_sub)

    existing_by_dir: dict[str, dict[str, dict[str, Any]]] = {}
    for rdir in sorted(remote_dirs):
        _resolve_folder(rdir, create=True)
        if skip_existing:
            items = ls(rdir, include_folders=False)
            existing_by_dir[rdir] = {str(it["name"]): it for it in items}

    worker_count = max(1, int(workers))
    per_worker_rate = (max_mb_s / worker_count) if max_mb_s > 0 else 0.0

    def _push_one(pair: tuple[Path, str]) -> str:
        resolved, rel_sub = pair
        parent_sub = os.path.dirname(rel_sub).replace("\\", "/")
        target_dir = (
            f"{remote_base}/{parent_sub}"
            if (remote_base and parent_sub)
            else (parent_sub or remote_base)
        )
        if skip_existing:
            existing_item = existing_by_dir.get(target_dir, {}).get(resolved.name)
            if existing_item is not None and _matches_local_file(
                resolved, existing_item, verify_md5=verify_md5
            ):
                return str(existing_item["id"])
        return upload(
            resolved,
            target_dir,
            remote_name=resolved.name,
            chunk_mb=chunk_mb,
            max_mb_s=per_worker_rate,
        )

    if worker_count == 1 or len(files) <= 1:
        return [_push_one(pair) for pair in files]

    with concurrent.futures.ThreadPoolExecutor(max_workers=worker_count) as pool:
        futures = [pool.submit(_push_one, pair) for pair in files]
        return [fut.result() for fut in futures]


def main(argv: list[str] | None = None) -> int:
    """Minimal CLI for shell scripts and detached job ``post_command`` hooks."""
    parser = argparse.ArgumentParser(
        prog="python -m colab_drive",
        description="Google Drive v3 REST API helper using RAM-only /dev/shm tokens",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("about", help="Show Drive storage quota")

    p_ls = sub.add_parser("ls", help="List files in a Drive directory")
    p_ls.add_argument("path", nargs="?", default="")
    p_ls.add_argument("--suffix", default="")
    p_ls.add_argument("--include-folders", action="store_true")

    p_ex = sub.add_parser("exists", help="Check whether a Drive path exists")
    p_ex.add_argument("path")

    p_mk = sub.add_parser("mkdir", help="Create a Drive folder recursively")
    p_mk.add_argument("path")

    p_cat = sub.add_parser("cat", help="Write raw Drive file bytes to stdout")
    p_cat.add_argument("remote_path")
    p_cat.add_argument("--max-mb-s", type=float, default=DEFAULT_MAX_MB_S)

    p_rm = sub.add_parser("rm", help="Trash (or permanently delete) a Drive file or folder")
    p_rm.add_argument("remote_path")
    p_rm.add_argument("--permanent", action="store_true")
    p_rm.add_argument("--missing-ok", action="store_true")

    p_dl = sub.add_parser("download", help="Download a file from Drive")
    p_dl.add_argument("remote_path")
    p_dl.add_argument("local_path")
    p_dl.add_argument("--max-mb-s", type=float, default=DEFAULT_MAX_MB_S)
    p_dl.add_argument("--verify-md5", action="store_true")

    p_dd = sub.add_parser("download-dir", help="Download matching files from a Drive directory")
    p_dd.add_argument("remote_dir")
    p_dd.add_argument("local_dir")
    p_dd.add_argument("--suffix", default="")
    p_dd.add_argument("--max-mb-s", type=float, default=DEFAULT_MAX_MB_S)
    p_dd.add_argument("--workers", type=int, default=1)
    p_dd.add_argument("--recursive", action="store_true")
    p_dd.add_argument("--verify-md5", action="store_true")

    p_up = sub.add_parser("upload", help="Upload a local file to a Drive directory")
    p_up.add_argument("local_path")
    p_up.add_argument("remote_dir")
    p_up.add_argument("--name", default=None)
    p_up.add_argument("--max-mb-s", type=float, default=DEFAULT_MAX_MB_S)

    p_ud = sub.add_parser("upload-dir", help="Upload a local directory to a Drive directory")
    p_ud.add_argument("local_dir")
    p_ud.add_argument("remote_dir")
    p_ud.add_argument("--no-recursive", action="store_true")
    p_ud.add_argument("--suffix", default="")
    p_ud.add_argument("--max-mb-s", type=float, default=DEFAULT_MAX_MB_S)
    p_ud.add_argument("--workers", type=int, default=1)
    p_ud.add_argument("--skip-existing", action="store_true")
    p_ud.add_argument("--verify-md5", action="store_true")

    args = parser.parse_args(argv)
    if args.cmd == "about":
        print(format_quota(about()))
    elif args.cmd == "ls":
        print(
            json.dumps(
                ls(args.path, suffix=args.suffix, include_folders=args.include_folders),
                indent=2,
                ensure_ascii=False,
            )
        )
    elif args.cmd == "exists":
        ok = exists(args.path)
        print("true" if ok else "false")
        return 0 if ok else 1
    elif args.cmd == "mkdir":
        print(mkdir(args.path))
    elif args.cmd == "cat":
        sys.stdout.buffer.write(read_bytes(args.remote_path, max_mb_s=args.max_mb_s))
        sys.stdout.buffer.flush()
    elif args.cmd == "rm":
        removed = delete(
            args.remote_path,
            permanent=bool(args.permanent),
            missing_ok=bool(args.missing_ok),
        )
        print("deleted" if removed else "missing")
    elif args.cmd == "download":
        print(
            download(
                args.remote_path,
                args.local_path,
                max_mb_s=args.max_mb_s,
                verify_md5=bool(args.verify_md5),
            )
        )
    elif args.cmd == "download-dir":
        paths = download_dir(
            args.remote_dir,
            args.local_dir,
            suffix=args.suffix,
            max_mb_s=args.max_mb_s,
            workers=args.workers,
            recursive=bool(args.recursive),
            verify_md5=bool(args.verify_md5),
        )
        print(json.dumps([str(p) for p in paths], indent=2, ensure_ascii=False))
    elif args.cmd == "upload":
        print(
            upload(
                args.local_path,
                args.remote_dir,
                remote_name=args.name,
                max_mb_s=args.max_mb_s,
            )
        )
    elif args.cmd == "upload-dir":
        ids = upload_dir(
            args.local_dir,
            args.remote_dir,
            recursive=not bool(args.no_recursive),
            suffix=args.suffix,
            max_mb_s=args.max_mb_s,
            workers=args.workers,
            skip_existing=bool(args.skip_existing),
            verify_md5=bool(args.verify_md5),
        )
        print(json.dumps(ids, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main(sys.argv[1:]))
