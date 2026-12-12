"""Lightweight Google Drive v3 REST API client for headless Google Colab runtimes.

Deployed automatically to Colab's ``site-packages/colab_drive.py`` by ``connect_drive``.
Reads short-lived OAuth access tokens dynamically from ``/dev/shm/.colab_drive_token.json``
(refreshed out-of-band by the local MCP server; zero ``refresh_token`` or external CLIs).

Usage inside Colab Python scripts::

    import colab_drive

    print(colab_drive.about())
    files = colab_drive.ls("datasets/train", suffix=".parquet")
    colab_drive.download("datasets/train/part0.parquet", "/tmp/work/part0.parquet")
    colab_drive.download_dir("datasets/train", "/tmp/work/train", suffix=".parquet")
    colab_drive.upload("/tmp/work/model.pt", "runs/exp01")

Usage from shell / detached job ``post_command`` hooks::

    python -m colab_drive upload "$COLAB_JOB_LOG" runs/exp01
    python -m colab_drive download datasets/data.tar.gz /tmp/work/data.tar.gz
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import secrets
import sys
import threading
import time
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
DEFAULT_MAX_MB_S = 25.0
DEFAULT_UPLOAD_CHUNK_MB = 16
DOWNLOAD_CHUNK_BYTES = 1024 * 1024
RETRYABLE_STATUSES: frozenset[int] = frozenset({401, 429, 500, 502, 503, 504})

_CACHE_LOCK = threading.Lock()
_FOLDER_CACHE: dict[str, str] = {}


def _http() -> Any:
    if _requests is None:  # pragma: no cover
        raise RuntimeError(
            "The 'requests' library is required for colab_drive (pre-installed on Google Colab)."
        )
    return _requests


def _sleep(seconds: float) -> None:
    if seconds > 0:
        time.sleep(seconds)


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


def _retry_delay(attempt: int, response: Any | None = None) -> float:
    if response is not None:
        raw_after = response.headers.get("Retry-After") if hasattr(response, "headers") else None
        if raw_after is not None:
            try:
                val = float(str(raw_after).strip())
                if val > 0:
                    return min(60.0, val)
            except ValueError:
                pass
    return float(min(30.0, 2**attempt))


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
    """Execute a Drive API request with fresh token reads and exponential backoff."""
    http = _http()
    req_exc_type = getattr(http, "RequestException", OSError)
    last_exc: Exception | None = None

    for attempt in range(max(1, retries)):
        headers = _auth_headers(extra_headers)
        try:
            resp = http.request(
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
            if attempt + 1 >= retries:
                raise
            _sleep(_retry_delay(attempt))
            continue

        if resp.status_code in ok_statuses:
            return resp

        if resp.status_code in RETRYABLE_STATUSES and attempt + 1 < retries:
            delay = _retry_delay(attempt, resp)
            if hasattr(resp, "close"):
                resp.close()
            _sleep(delay)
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
        "fields": "files(id,name,size,mimeType)",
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
            "fields": "nextPageToken, files(id,name,size,mimeType)",
            "pageSize": 1000,
            **_list_params(team_drive),
        }
        if page_token:
            params["pageToken"] = page_token
        resp = _request("GET", API_FILES, params=params)
        payload = resp.json()
        for item in payload.get("files", []):
            name = str(item.get("name", ""))
            if not suffix or name.endswith(suffix):
                entries.append(item)
        page_token = payload.get("nextPageToken")
        if not page_token:
            break

    entries.sort(key=lambda item: str(item.get("name", "")))
    return entries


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
    rate_bps = max_mb_s * 1024 * 1024 if max_mb_s > 0 else 0.0
    params: dict[str, Any] = {"alt": "media"}
    if team_drive:
        params["supportsAllDrives"] = "true"

    http = _http()
    req_exc_type = getattr(http, "RequestException", OSError)

    for attempt in range(max(1, retries)):
        try:
            t0 = time.monotonic()
            written = 0
            resp = http.get(
                f"{API_FILES}/{file_id}",
                params=params,
                headers=_auth_headers(),
                stream=True,
                timeout=120,
            )
            try:
                if resp.status_code in RETRYABLE_STATUSES and attempt + 1 < retries:
                    delay = _retry_delay(attempt, resp)
                    _sleep(delay)
                    continue
                resp.raise_for_status()
                raw_cl = resp.headers.get("Content-Length") if hasattr(resp, "headers") else None
                content_length = (
                    int(raw_cl) if raw_cl is not None and str(raw_cl).isdigit() else None
                )
                with tmp.open("wb") as fp:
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

            if content_length is not None and written != content_length:
                raise OSError(
                    f"Short download for {dst.name}: got {written} bytes, "
                    f"Content-Length={content_length}"
                )
            if expected_size is not None and written != expected_size:
                raise OSError(
                    f"Short download for {dst.name}: got {written} bytes, expected {expected_size}"
                )
            os.replace(tmp, dst)
            return dst
        except (OSError, TimeoutError, req_exc_type):
            tmp.unlink(missing_ok=True)
            if attempt + 1 >= retries:
                raise
            _sleep(_retry_delay(attempt))

    raise RuntimeError(f"Download failed after {retries} attempts: {file_id}")


def download(
    remote_path: str,
    local_path: str | Path,
    *,
    max_mb_s: float = DEFAULT_MAX_MB_S,
    overwrite: bool = True,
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
    if (
        not overwrite
        and dst.is_file()
        and expected_size is not None
        and dst.stat().st_size == expected_size
    ):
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
) -> list[Path]:
    """Download matching files from a Drive directory with gentle single-stream default."""
    _, team_drive = _root_context()
    target_dir = Path(local_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    items = ls(remote_dir, suffix=suffix, include_folders=False)
    worker_count = max(1, int(workers))
    per_worker_rate = (max_mb_s / worker_count) if max_mb_s > 0 else 0.0

    def _fetch_one(item: dict[str, Any]) -> Path:
        dst = target_dir / str(item["name"])
        expected_size = int(item["size"]) if item.get("size") is not None else None
        if (
            skip_existing
            and dst.is_file()
            and expected_size is not None
            and dst.stat().st_size == expected_size
        ):
            return dst
        return _download_file_id(
            str(item["id"]),
            dst,
            expected_size=expected_size,
            max_mb_s=per_worker_rate,
            team_drive=team_drive,
        )

    if worker_count == 1 or len(items) <= 1:
        return [_fetch_one(item) for item in items]

    with concurrent.futures.ThreadPoolExecutor(max_workers=worker_count) as pool:
        futures = [pool.submit(_fetch_one, item) for item in items]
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
                for attempt in range(6):
                    hdrs = _auth_headers(chunk_headers)
                    try:
                        resp = http.put(upload_url, headers=hdrs, data=data, timeout=180)
                    except (OSError, TimeoutError, req_exc_type):
                        if attempt == 5:
                            raise
                        _sleep(_retry_delay(attempt))
                        continue

                    if resp.status_code in (200, 201):
                        return str(resp.json()["id"])
                    if resp.status_code == 308:
                        chunk_done = True
                        break
                    if resp.status_code in (404, 410) and session_attempt < 2:
                        restart_session = True
                        break
                    if resp.status_code in RETRYABLE_STATUSES and attempt < 5:
                        _sleep(_retry_delay(attempt, resp))
                        continue
                    resp.raise_for_status()

                if restart_session:
                    break
                if not chunk_done:
                    raise RuntimeError(f"Upload chunk did not complete at offset {offset}: {src}")

                offset += n
                sent_total += n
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

    p_dl = sub.add_parser("download", help="Download a file from Drive")
    p_dl.add_argument("remote_path")
    p_dl.add_argument("local_path")
    p_dl.add_argument("--max-mb-s", type=float, default=DEFAULT_MAX_MB_S)

    p_dd = sub.add_parser("download-dir", help="Download matching files from a Drive directory")
    p_dd.add_argument("remote_dir")
    p_dd.add_argument("local_dir")
    p_dd.add_argument("--suffix", default="")
    p_dd.add_argument("--max-mb-s", type=float, default=DEFAULT_MAX_MB_S)
    p_dd.add_argument("--workers", type=int, default=1)

    p_up = sub.add_parser("upload", help="Upload a local file to a Drive directory")
    p_up.add_argument("local_path")
    p_up.add_argument("remote_dir")
    p_up.add_argument("--name", default=None)
    p_up.add_argument("--max-mb-s", type=float, default=DEFAULT_MAX_MB_S)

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
    elif args.cmd == "download":
        print(download(args.remote_path, args.local_path, max_mb_s=args.max_mb_s))
    elif args.cmd == "download-dir":
        paths = download_dir(
            args.remote_dir,
            args.local_dir,
            suffix=args.suffix,
            max_mb_s=args.max_mb_s,
            workers=args.workers,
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
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main(sys.argv[1:]))
