"""Tests for native Drive OAuth minting, connect code, and remote `colab_drive` REST client."""

from __future__ import annotations

import ast
import datetime as dt
import io
import json
import os
import urllib.error
from pathlib import Path
from typing import Any

import pytest

from colab_headless_mcp import auth, drive, remote_drive


class _FakeUrllibResp:
    def __init__(self, payload: dict[str, Any]) -> None:
        self._body = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> _FakeUrllibResp:
        return self

    def __exit__(self, *_exc: object) -> None:
        return None


class _FakeHttpResponse:
    def __init__(
        self,
        status_code: int = 200,
        *,
        json_data: Any = None,
        body: bytes = b"",
        headers: dict[str, str] | None = None,
    ) -> None:
        self.status_code = status_code
        self._json_data = json_data
        self._body = body
        self.headers = dict(headers or {})
        self.closed = False

    def json(self) -> Any:
        if self._json_data is not None:
            return self._json_data
        return json.loads(self._body.decode("utf-8"))

    def iter_content(self, chunk_size: int = 1024 * 1024):
        for idx in range(0, len(self._body), chunk_size):
            yield self._body[idx : idx + chunk_size]

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def close(self) -> None:
        self.closed = True


# ----------------------------------------------------------------------
# Local OAuth token minting & bootstrap code generation
# ----------------------------------------------------------------------


def test_token_ttl_seconds_handles_nanoseconds_and_tz():
    now = dt.datetime(2026, 12, 12, 12, 0, 0, tzinfo=dt.timezone.utc)
    # 2026-12-12T20:05:39.251934233+08:00 == 12:05:39.251934 UTC -> 339s remaining.
    assert drive.token_ttl_seconds("2026-12-12T20:05:39.251934233+08:00", now=now) == 339
    assert drive.token_ttl_seconds("2026-12-12T13:00:00Z", now=now) == 3600
    assert drive.token_ttl_seconds("not-a-timestamp", now=now) is None


def test_mint_ephemeral_drive_token_missing_or_incomplete_raises_setup_guide(tmp_path: Path):
    missing = tmp_path / "drive_token.json"
    with pytest.raises(drive.DriveSetupError, match="auth-drive"):
        drive.mint_ephemeral_drive_token(missing)

    missing.write_text("{bad json", encoding="utf-8")
    with pytest.raises(drive.DriveSetupError, match="Malformed"):
        drive.mint_ephemeral_drive_token(missing)

    auth.write_private_json(missing, {"client_id": "cid-only"})
    with pytest.raises(drive.DriveSetupError, match="Incomplete"):
        drive.mint_ephemeral_drive_token(missing)


def test_mint_reuses_fresh_cached_token_and_refreshes_via_oauth_when_stale(
    tmp_path: Path, monkeypatch
):
    now = dt.datetime(2026, 12, 12, 12, 0, 0, tzinfo=dt.timezone.utc)
    token_file = tmp_path / "drive_token.json"
    auth.write_private_json(
        token_file,
        {
            "type": "authorized_user",
            "client_id": "my-cid.apps.googleusercontent.com",
            "client_secret": "top_secret_client_999",
            "refresh_token": "1//must_never_leave_localhost_888",
            "scope": "https://www.googleapis.com/auth/drive",
            "access_token": "ya29.still_fresh_tok",
            "expiry": "2026-12-12T12:55:00Z",
            "root_folder_id": "1RootFolder",
            "team_drive": "0ATeamDrive",
        },
    )

    def fail_if_http_called(*_a, **_kw):
        raise AssertionError("OAuth refresh should not be called when cached token >= min_ttl")

    monkeypatch.setattr(auth.urllib.request, "urlopen", fail_if_http_called)
    reused = drive.mint_ephemeral_drive_token(token_file, min_ttl_seconds=2400, now=now)
    assert reused.access_token == "ya29.still_fresh_tok"
    assert reused.ttl_seconds == 3300
    assert reused.refreshed is False
    assert reused.root_folder_id == "1RootFolder"
    assert reused.team_drive == "0ATeamDrive"
    ram_obj = json.loads(reused.ram_payload_json)
    assert ram_obj == {
        "access_token": "ya29.still_fresh_tok",
        "expiry": "2026-12-12T12:55:00Z",
        "root_folder_id": "1RootFolder",
        "team_drive": "0ATeamDrive",
    }
    assert "must_never_leave_localhost" not in reused.ram_payload_json
    assert "top_secret_client" not in reused.ram_payload_json

    # Simulate stale cached token (only 7 min left < 2400s): must call Google OAuth token endpoint.
    stale_doc = json.loads(token_file.read_text(encoding="utf-8"))
    stale_doc["expiry"] = "2026-12-12T12:07:00Z"
    auth.write_private_json(token_file, stale_doc)

    seen_urls: list[str] = []

    def fake_urlopen(req, timeout=30):
        seen_urls.append(req.full_url)
        body = req.data.decode("utf-8")
        assert "grant_type=refresh_token" in body
        assert "refresh_token=1%2F%2Fmust_never_leave_localhost_888" in body
        return _FakeUrllibResp({"access_token": "ya29.brand_new_60m_tok", "expires_in": 3600})

    monkeypatch.setattr(auth.urllib.request, "urlopen", fake_urlopen)
    minted = drive.mint_ephemeral_drive_token(token_file, min_ttl_seconds=2400, now=now)
    assert seen_urls == [auth.TOKEN_URL]
    assert minted.access_token == "ya29.brand_new_60m_tok"
    assert minted.expiry == "2026-12-12T13:00:00Z"
    assert minted.ttl_seconds == 3600
    assert minted.refreshed is True

    # Local cache file updated atomically with 0600 permissions while preserving refresh_token.
    persisted = json.loads(token_file.read_text(encoding="utf-8"))
    assert persisted["access_token"] == "ya29.brand_new_60m_tok"
    assert persisted["expiry"] == "2026-12-12T13:00:00Z"
    assert persisted["refresh_token"] == "1//must_never_leave_localhost_888"
    if os.name == "posix":
        assert (token_file.stat().st_mode & 0o777) == 0o600

    # Refresh error must redact client_secret and refresh_token.
    def fake_err(req, timeout=30):
        raise urllib.error.HTTPError(
            req.full_url,
            400,
            "Bad Request",
            {},
            io.BytesIO(b"bad top_secret_client_999 and 1//must_never_leave_localhost_888"),
        )

    monkeypatch.setattr(auth.urllib.request, "urlopen", fake_err)
    with pytest.raises(RuntimeError) as exc_info:
        drive.mint_ephemeral_drive_token(token_file, force_refresh=True, now=now)
    assert "top_secret_client_999" not in str(exc_info.value)
    assert "must_never_leave_localhost_888" not in str(exc_info.value)


def test_build_drive_connect_code_is_valid_python_and_zero_rclone():
    tok = drive.EphemeralDriveToken(
        access_token="ya29.ephemeral_tok",
        expiry="2026-12-12T13:00:00Z",
        ttl_seconds=3600,
        refreshed=True,
    )
    code = drive.build_drive_connect_code(tok, deploy_client=True, verify_quota=True)
    ast.parse(code)
    assert drive.EPHEMERAL_SHM_DRIVE_TOKEN in code
    assert "0o600" in code
    assert "_deploy_colab_drive" in code
    assert "colab_drive.about()" in code or "_colab_drive.about()" in code
    assert "rclone" not in code.lower()
    assert "refresh_token" not in code

    fast_code = drive.build_drive_connect_code(tok, deploy_client=False, verify_quota=False)
    ast.parse(fast_code)
    assert "_deploy_colab_drive" not in fast_code
    assert "_colab_drive.about()" not in fast_code
    assert "print('OK')" in fast_code


# ----------------------------------------------------------------------
# Remote `colab_drive` REST client tests (mocked HTTP transport)
# ----------------------------------------------------------------------


@pytest.fixture
def drive_token_env(tmp_path: Path, monkeypatch) -> Path:
    tok_path = tmp_path / ".colab_drive_token.json"
    tok_path.write_text(
        json.dumps({"access_token": "tok_v1", "expiry": "2026-12-12T14:00:00Z"}),
        encoding="utf-8",
    )
    monkeypatch.setenv(remote_drive.TOKEN_PATH_ENV, str(tok_path))
    monkeypatch.delenv(remote_drive.TOKEN_JSON_ENV, raising=False)
    remote_drive.clear_cache()
    monkeypatch.setattr(remote_drive, "_sleep", lambda _s: None)
    return tok_path


def test_remote_drive_about_ls_exists_mkdir_and_401_token_reread(
    drive_token_env: Path, monkeypatch
):
    seen_auth: list[str] = []
    seen_extra: list[str | None] = []
    mkdir_calls = 0

    class FakeHttp:
        RequestException = RuntimeError

        def request(
            self,
            method: str,
            url: str,
            *,
            params=None,
            json=None,
            data=None,
            headers=None,
            stream=False,
            timeout=120,
        ):
            hdrs = dict(headers or {})
            seen_auth.append(hdrs.get("Authorization", ""))
            seen_extra.append(hdrs.get("X-Test-Header"))

            # First /about call returns 401 -> simulate background hot-refresh writing tok_v2!
            if url == remote_drive.API_ABOUT and hdrs.get("Authorization") == "Bearer tok_v1":
                drive_token_env.write_text(
                    '{"access_token":"tok_v2","expiry":"2026-12-12T15:00:00Z"}'
                )
                return _FakeHttpResponse(401)
            if url == remote_drive.API_ABOUT:
                return _FakeHttpResponse(
                    200,
                    json_data={
                        "storageQuota": {
                            "usage": str(10 * 1024**3),
                            "limit": str(100 * 1024**3),
                        }
                    },
                )

            if url == remote_drive.API_FILES and method == "GET":
                q = (params or {}).get("q", "")
                if "name = 'datasets'" in q:
                    return _FakeHttpResponse(
                        200, json_data={"files": [{"id": "f_ds", "name": "datasets"}]}
                    )
                if "name = 'new_sub'" in q:
                    nonlocal mkdir_calls
                    return _FakeHttpResponse(
                        200,
                        json_data={
                            "files": [{"id": "f_sub", "name": "new_sub"}] if mkdir_calls > 0 else []
                        },
                    )
                if "name = 'missing.bin'" in q:
                    return _FakeHttpResponse(200, json_data={"files": []})
                if "name = 'b.parquet'" in q:
                    return _FakeHttpResponse(
                        200, json_data={"files": [{"id": "id_b", "name": "b.parquet", "size": "4"}]}
                    )
                if "'f_ds' in parents" in q:
                    if not (params or {}).get("pageToken"):
                        return _FakeHttpResponse(
                            200,
                            json_data={
                                "nextPageToken": "p2",
                                "files": [
                                    {"id": "id_b", "name": "b.parquet", "size": "4"},
                                    {"id": "id_txt", "name": "notes.txt", "size": "2"},
                                ],
                            },
                        )
                    return _FakeHttpResponse(
                        200,
                        json_data={"files": [{"id": "id_a", "name": "a.parquet", "size": "3"}]},
                    )

            if url == remote_drive.API_FILES and method == "POST":
                mkdir_calls += 1
                assert json["mimeType"] == remote_drive.FOLDER_MIME
                assert json["parents"] == ["f_ds"]
                return _FakeHttpResponse(200, json_data={"id": "f_sub"})

            raise AssertionError(f"Unexpected request: {method} {url} {params}")

    monkeypatch.setattr(remote_drive, "_requests", FakeHttp())

    # Verify _request preserves extra_headers across 401 retry and re-reads refreshed token.
    resp = remote_drive._request(
        "GET",
        remote_drive.API_ABOUT,
        params={"fields": "storageQuota"},
        extra_headers={"X-Test-Header": "keep-me"},
    )
    assert resp.status_code == 200
    assert seen_auth == ["Bearer tok_v1", "Bearer tok_v2"]
    assert seen_extra == ["keep-me", "keep-me"]

    about_data = remote_drive.about()
    assert remote_drive.format_quota(about_data) == "Used: 10.00 GiB / 100.00 GiB (Free: 90.00 GiB)"
    assert remote_drive.format_quota({"storageQuota": {"usage": str(2 * 1024**3)}}) == (
        "Used: 2.00 GiB (Unlimited)"
    )

    listed = remote_drive.ls("datasets", suffix=".parquet")
    assert [f["name"] for f in listed] == ["a.parquet", "b.parquet"]

    assert remote_drive.exists("datasets/b.parquet") is True
    assert remote_drive.exists("datasets/missing.bin") is False

    created_id = remote_drive.mkdir("datasets/new_sub")
    assert created_id == "f_sub"
    assert mkdir_calls == 1
    # Second mkdir hits folder cache without another POST.
    assert remote_drive.mkdir("datasets/new_sub") == "f_sub"
    assert mkdir_calls == 1


def test_remote_drive_download_atomic_part_check_retry_and_download_dir(
    drive_token_env: Path, tmp_path: Path, monkeypatch
):
    sleeps: list[float] = []
    monkeypatch.setattr(remote_drive, "_sleep", lambda s: sleeps.append(s))

    get_calls = 0

    class FakeHttp:
        RequestException = RuntimeError

        def request(self, method: str, url: str, *, params=None, **_kw):
            q = (params or {}).get("q", "")
            if "name = 'data'" in q:
                return _FakeHttpResponse(
                    200, json_data={"files": [{"id": "f_data", "name": "data"}]}
                )
            if "name = 'a.bin'" in q:
                return _FakeHttpResponse(
                    200, json_data={"files": [{"id": "id_a", "name": "a.bin", "size": "6"}]}
                )
            if "'f_data' in parents" in q:
                return _FakeHttpResponse(
                    200,
                    json_data={
                        "files": [
                            {"id": "id_a", "name": "a.bin", "size": "6"},
                            {"id": "id_b", "name": "b.bin", "size": "5"},
                        ]
                    },
                )
            raise AssertionError(f"Unexpected request: {method} {url} {params}")

        def get(self, url: str, *, params=None, headers=None, stream=False, timeout=120):
            nonlocal get_calls
            get_calls += 1
            if url.endswith("/id_a"):
                if get_calls == 1:
                    # First attempt simulates 429 rate limit with Retry-After header.
                    return _FakeHttpResponse(429, headers={"Retry-After": "3"})
                if get_calls == 2:
                    # Second attempt simulates truncated stream (short read -> .part unlinked).
                    return _FakeHttpResponse(200, body=b"abc", headers={"Content-Length": "6"})
                return _FakeHttpResponse(200, body=b"abcdef", headers={"Content-Length": "6"})
            if url.endswith("/id_b"):
                return _FakeHttpResponse(200, body=b"12345", headers={"Content-Length": "5"})
            raise AssertionError(f"Unexpected GET: {url}")

    monkeypatch.setattr(remote_drive, "_requests", FakeHttp())

    dst_a = tmp_path / "out" / "a.bin"
    out_path = remote_drive.download("data/a.bin", dst_a, max_mb_s=0)
    assert out_path == dst_a
    assert dst_a.read_bytes() == b"abcdef"
    assert not list(dst_a.parent.glob("*.part"))
    assert get_calls == 3
    assert 3.0 in sleeps

    # download_dir with skip_existing=True skips intact a.bin and fetches only b.bin.
    fetched = remote_drive.download_dir(
        "data", tmp_path / "out", suffix=".bin", max_mb_s=0, workers=2, skip_existing=True
    )
    assert sorted(p.name for p in fetched) == ["a.bin", "b.bin"]
    assert (tmp_path / "out" / "b.bin").read_bytes() == b"12345"
    assert get_calls == 4  # Only b.bin was fetched!


def test_remote_drive_resumable_upload_create_overwrite_401_and_empty_file(
    drive_token_env: Path, tmp_path: Path, monkeypatch
):
    payload = b"X" * (1024 * 1024) + b"Y" * (512 * 1024)  # 1.5 MiB -> 2 chunks with chunk_mb=1
    src = tmp_path / "model.bin"
    src.write_bytes(payload)

    empty_src = tmp_path / "empty.txt"
    empty_src.write_bytes(b"")

    init_calls: list[tuple[str, str, dict[str, Any]]] = []
    put_calls: list[tuple[str, str, int]] = []
    received_chunks: dict[str, bytearray] = {}
    existing_map: dict[str, str] = {}
    put_401_triggered = False

    class FakeHttp:
        RequestException = RuntimeError

        def request(self, method: str, url: str, *, params=None, json=None, headers=None, **_kw):
            if url == remote_drive.API_FILES and method == "GET":
                q = (params or {}).get("q", "")
                if "name = 'runs'" in q:
                    return _FakeHttpResponse(
                        200, json_data={"files": [{"id": "f_runs", "name": "runs"}]}
                    )
                for fname, fid in existing_map.items():
                    if f"name = '{fname}'" in q:
                        return _FakeHttpResponse(
                            200, json_data={"files": [{"id": fid, "name": fname}]}
                        )
                return _FakeHttpResponse(200, json_data={"files": []})

            if url.startswith(remote_drive.API_UPLOAD):
                assert (params or {}).get("uploadType") == "resumable"
                init_calls.append((method, url, dict(json or {})))
                session_id = f"sess_{len(init_calls)}"
                received_chunks[session_id] = bytearray()
                return _FakeHttpResponse(
                    200, headers={"Location": f"https://upload.invalid/{session_id}"}
                )

            raise AssertionError(f"Unexpected request: {method} {url} {params}")

        def put(self, url: str, *, headers=None, data=b"", timeout=180):
            nonlocal put_401_triggered
            hdrs = dict(headers or {})
            session_id = url.rsplit("/", 1)[-1]
            put_calls.append(
                (hdrs.get("Authorization", ""), hdrs.get("Content-Range", ""), len(data))
            )

            # Trigger 401 on the second chunk of session 1 and hot-refresh token file.
            if (
                session_id == "sess_1"
                and len(received_chunks[session_id]) > 0
                and not put_401_triggered
            ):
                put_401_triggered = True
                drive_token_env.write_text(
                    '{"access_token":"tok_v2","expiry":"2026-12-12T16:00:00Z"}'
                )
                return _FakeHttpResponse(401)

            received_chunks[session_id].extend(data)
            content_range = hdrs.get("Content-Range", "")
            if not content_range:
                return _FakeHttpResponse(200, json_data={"id": f"file_{session_id}"})
            span, total_s = content_range.replace("bytes ", "").split("/")
            _, end_s = span.split("-")
            if int(end_s) + 1 >= int(total_s):
                return _FakeHttpResponse(200, json_data={"id": f"file_{session_id}"})
            return _FakeHttpResponse(308)

    monkeypatch.setattr(remote_drive, "_requests", FakeHttp())

    # 1. Create new file (POST) with 2 chunks and mid-upload 401 recovery.
    fid1 = remote_drive.upload(src, "runs", chunk_mb=1, max_mb_s=0)
    assert fid1 == "file_sess_1"
    assert init_calls[0][0] == "POST"
    assert bytes(received_chunks["sess_1"]) == payload
    assert put_calls[0][0] == "Bearer tok_v1"
    assert put_calls[-1][0] == "Bearer tok_v2"

    # 2. Overwrite existing file (PATCH).
    existing_map["model.bin"] = fid1
    fid2 = remote_drive.upload(src, "runs", chunk_mb=2, max_mb_s=0)
    assert fid2 == "file_sess_2"
    assert init_calls[1][0] == "PATCH"
    assert init_calls[1][1].endswith(f"/{fid1}")

    # 3. Upload 0-byte empty file cleanly.
    fid3 = remote_drive.upload(empty_src, "runs", max_mb_s=0)
    assert fid3 == "file_sess_3"
    assert bytes(received_chunks["sess_3"]) == b""


def test_remote_drive_cli_subcommands(drive_token_env: Path, tmp_path: Path, monkeypatch, capsys):
    monkeypatch.setattr(
        remote_drive, "about", lambda: {"storageQuota": {"usage": "0", "limit": str(2 * 1024**3)}}
    )
    assert remote_drive.main(["about"]) == 0
    assert "2.00 GiB" in capsys.readouterr().out

    monkeypatch.setattr(
        remote_drive,
        "ls",
        lambda p, suffix="", include_folders=False: [{"name": "x.pt"}],
    )
    assert remote_drive.main(["ls", "runs", "--suffix", ".pt"]) == 0
    assert json.loads(capsys.readouterr().out) == [{"name": "x.pt"}]

    monkeypatch.setattr(remote_drive, "exists", lambda p: p == "ok")
    assert remote_drive.main(["exists", "ok"]) == 0
    assert capsys.readouterr().out.strip() == "true"
    assert remote_drive.main(["exists", "nope"]) == 1
    assert capsys.readouterr().out.strip() == "false"

    monkeypatch.setattr(
        remote_drive,
        "upload",
        lambda lp, rd, remote_name=None, max_mb_s=25.0: "fid_9",
    )
    assert remote_drive.main(["upload", str(tmp_path / "f"), "runs"]) == 0
    assert capsys.readouterr().out.strip() == "fid_9"


def test_remote_drive_throttling_and_upload_session_restart_on_404(
    drive_token_env: Path, tmp_path: Path, monkeypatch
):
    sleeps: list[float] = []
    monkeypatch.setattr(remote_drive, "_sleep", lambda s: sleeps.append(s))

    src = tmp_path / "big.bin"
    src.write_bytes(b"Z" * (1024 * 1024))  # 1 MiB

    sessions = 0
    saw_404 = False

    class FakeHttp:
        RequestException = RuntimeError

        def request(self, method: str, url: str, *, params=None, json=None, **_kw):
            nonlocal sessions
            if url == remote_drive.API_FILES and method == "GET":
                q = (params or {}).get("q", "")
                if "name = 'runs'" in q:
                    return _FakeHttpResponse(
                        200, json_data={"files": [{"id": "f_runs", "name": "runs"}]}
                    )
                return _FakeHttpResponse(200, json_data={"files": []})
            if url.startswith(remote_drive.API_UPLOAD):
                sessions += 1
                return _FakeHttpResponse(
                    200, headers={"Location": f"https://upload.invalid/s{sessions}"}
                )
            raise AssertionError(f"Unexpected: {method} {url}")

        def put(self, url: str, *, headers=None, data=b"", timeout=180):
            nonlocal saw_404
            if not saw_404:
                saw_404 = True
                return _FakeHttpResponse(404)
            return _FakeHttpResponse(200, json_data={"id": "fid_restarted"})

        def get(self, url: str, *, params=None, headers=None, stream=False, timeout=120):
            return _FakeHttpResponse(
                200,
                body=b"A" * (1024 * 1024),
                headers={"Content-Length": str(1024 * 1024)},
            )

    monkeypatch.setattr(remote_drive, "_requests", FakeHttp())

    # 1 MiB download throttled to 0.5 MiB/s must invoke _sleep (~2s).
    dst = tmp_path / "throttled.bin"
    remote_drive._download_file_id("fid", dst, expected_size=1024 * 1024, max_mb_s=0.5)
    assert dst.stat().st_size == 1024 * 1024
    assert any(s > 0.5 for s in sleeps)

    # 404 on resumable PUT restarts upload session transparently and finishes.
    fid = remote_drive.upload(src, "runs", chunk_mb=1, max_mb_s=0)
    assert fid == "fid_restarted"
    assert sessions == 2


def test_remote_drive_new_sync_apis_session_pooling_locking_and_resumable_range(
    drive_token_env: Path, tmp_path: Path, monkeypatch
):
    import hashlib
    import threading

    # 1. Thread-local requests.Session() pooling.
    sessions_created = 0

    class PoolHttp:
        RequestException = RuntimeError

        class Session:
            def __init__(self) -> None:
                nonlocal sessions_created
                sessions_created += 1

    monkeypatch.setattr(remote_drive, "_requests", PoolHttp())
    s1 = remote_drive._get_transport()
    s2 = remote_drive._get_transport()
    assert s1 is s2
    assert sessions_created == 1

    # 2. read_bytes, delete (trash/permanent/missing_ok), orderBy, and concurrent mkdir lock.
    seen_orders: list[str | None] = []
    seen_fields: list[str | None] = []
    mkdir_posts = 0
    mkdir_lock = threading.Lock()
    patched_trash: list[str] = []
    hard_deleted: list[str] = []
    folder_exists = False

    class SyncFakeHttp:
        RequestException = RuntimeError

        def request(self, method: str, url: str, *, params=None, json=None, **_kw):
            nonlocal mkdir_posts, folder_exists
            q = (params or {}).get("q", "")
            if url == remote_drive.API_FILES and method == "GET":
                seen_orders.append((params or {}).get("orderBy"))
                seen_fields.append((params or {}).get("fields"))
                if "name = 'manifest.json'" in q:
                    return _FakeHttpResponse(
                        200,
                        json_data={
                            "files": [
                                {
                                    "id": "id_man",
                                    "name": "manifest.json",
                                    "size": "4",
                                    "md5Checksum": hashlib.md5(b"{}\n\n").hexdigest(),
                                    "modifiedTime": "2026-12-22T00:00:00Z",
                                }
                            ]
                        },
                    )
                if "name = 'shared_dir'" in q:
                    with mkdir_lock:
                        files = [{"id": "f_shared", "name": "shared_dir"}] if folder_exists else []
                    return _FakeHttpResponse(200, json_data={"files": files})
                if "name = 'gone.bin'" in q:
                    return _FakeHttpResponse(200, json_data={"files": []})
                return _FakeHttpResponse(200, json_data={"files": []})
            if url == remote_drive.API_FILES and method == "POST":
                import time as _t

                _t.sleep(0.03)
                with mkdir_lock:
                    mkdir_posts += 1
                    folder_exists = True
                return _FakeHttpResponse(200, json_data={"id": "f_shared"})
            if url.endswith("/id_man") and method == "PATCH":
                assert json == {"trashed": True}
                patched_trash.append("id_man")
                return _FakeHttpResponse(200, json_data={"id": "id_man"})
            if url.endswith("/id_man") and method == "DELETE":
                hard_deleted.append("id_man")
                return _FakeHttpResponse(204)
            raise AssertionError(f"Unexpected: {method} {url} {params}")

        def get(self, url: str, *, params=None, headers=None, stream=False, timeout=120):
            return _FakeHttpResponse(200, body=b"{}\n\n", headers={"Content-Length": "4"})

    monkeypatch.setattr(remote_drive, "_requests", SyncFakeHttp())
    assert remote_drive.read_bytes("manifest.json", max_mb_s=0) == b"{}\n\n"
    assert "modifiedTime desc" in seen_orders
    assert any(f and "md5Checksum" in f and "modifiedTime" in f for f in seen_fields)

    assert remote_drive.delete("manifest.json") is True
    assert patched_trash == ["id_man"]
    assert remote_drive.delete("manifest.json", permanent=True) is True
    assert hard_deleted == ["id_man"]
    assert remote_drive.delete("gone.bin", missing_ok=True) is False
    with pytest.raises(FileNotFoundError):
        remote_drive.delete("gone.bin")

    # Concurrent mkdir for same path must issue exactly one POST.
    remote_drive.clear_cache()
    ids: list[str] = []
    threads = [
        threading.Thread(target=lambda: ids.append(remote_drive.mkdir("shared_dir")))
        for _ in range(4)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)
    assert ids == ["f_shared"] * 4
    assert mkdir_posts == 1

    # 3. Recursive download_dir + verify_md5 catches same-size modified local file.
    local_dir = tmp_path / "dl_rec"
    (local_dir / "sub").mkdir(parents=True)
    stale_file = local_dir / "sub" / "item.bin"
    stale_file.write_bytes(b"XXXX")  # same length (4) as "GOOD", different MD5!
    good_md5 = hashlib.md5(b"GOOD").hexdigest()

    monkeypatch.setattr(
        remote_drive,
        "ls",
        lambda path="", suffix="", include_folders=False: (
            [{"id": "d_sub", "name": "sub", "mimeType": remote_drive.FOLDER_MIME}]
            if path == "lake"
            else [
                {
                    "id": "id_item",
                    "name": "item.bin",
                    "size": "4",
                    "md5Checksum": good_md5,
                    "mimeType": "application/octet-stream",
                }
            ]
        ),
    )

    class ItemHttp:
        RequestException = RuntimeError

        def get(self, url: str, **_kw):
            return _FakeHttpResponse(200, body=b"GOOD", headers={"Content-Length": "4"})

    monkeypatch.setattr(remote_drive, "_requests", ItemHttp())
    fetched = remote_drive.download_dir(
        "lake", local_dir, max_mb_s=0, recursive=True, skip_existing=True, verify_md5=True
    )
    assert [p.relative_to(local_dir).as_posix() for p in fetched] == ["sub/item.bin"]
    assert stale_file.read_bytes() == b"GOOD"

    # 4. upload_dir with skip_existing & verify_md5 skips intact files and uploads new ones.
    up_src = tmp_path / "bundle"
    (up_src / "nested").mkdir(parents=True)
    (up_src / "same.bin").write_bytes(b"SAME")
    (up_src / "nested" / "new.bin").write_bytes(b"NEW!")
    monkeypatch.setattr(remote_drive, "_resolve_folder", lambda p, create=False: f"fid_{p}")
    monkeypatch.setattr(
        remote_drive,
        "ls",
        lambda path="", include_folders=False: (
            [
                {
                    "id": "existing_same",
                    "name": "same.bin",
                    "size": "4",
                    "md5Checksum": hashlib.md5(b"SAME").hexdigest(),
                }
            ]
            if path == "runs/b"
            else []
        ),
    )
    uploaded_names: list[tuple[str, str]] = []
    monkeypatch.setattr(
        remote_drive,
        "upload",
        lambda lp, rd, remote_name=None, chunk_mb=16, max_mb_s=25.0: (
            uploaded_names.append((remote_name or Path(lp).name, rd)) or "new_id"
        ),
    )
    out_ids = remote_drive.upload_dir(
        up_src, "runs/b", skip_existing=True, verify_md5=True, max_mb_s=0
    )
    assert sorted(out_ids) == ["existing_same", "new_id"]
    assert uploaded_names == [("new.bin", "runs/b/nested")]


def test_remote_drive_extended_401_and_resumable_308_range_reconciliation(
    drive_token_env: Path, tmp_path: Path, monkeypatch
):
    calls_401 = 0

    class AuthRetryHttp:
        RequestException = RuntimeError

        def request(self, method: str, url: str, **_kw):
            nonlocal calls_401
            calls_401 += 1
            if calls_401 <= 7:
                return _FakeHttpResponse(401)
            return _FakeHttpResponse(200, json_data={"storageQuota": {"usage": "0"}})

    monkeypatch.setattr(remote_drive, "_requests", AuthRetryHttp())
    assert remote_drive.about() == {"storageQuota": {"usage": "0"}}
    assert calls_401 == 8

    # Resumable upload handles 308 Range partial offset and queries bytes */total on error.
    big = tmp_path / "resume.bin"
    big.write_bytes(b"0123456789ABCDEF")
    queried_status = False
    first_chunk_err = True
    seen_ranges: list[str] = []

    class RangeResumeHttp:
        RequestException = RuntimeError

        def request(self, method: str, url: str, *, params=None, **_kw):
            if url == remote_drive.API_FILES:
                q = (params or {}).get("q", "")
                if "name = 'runs'" in q:
                    return _FakeHttpResponse(200, json_data={"files": [{"id": "f_runs"}]})
                return _FakeHttpResponse(200, json_data={"files": []})
            return _FakeHttpResponse(200, headers={"Location": "https://upload.invalid/res"})

        def put(self, url: str, *, headers=None, data=b"", timeout=180):
            nonlocal queried_status, first_chunk_err
            cr = (headers or {}).get("Content-Range", "")
            seen_ranges.append(cr)
            if cr == "bytes */16":
                queried_status = True
                return _FakeHttpResponse(308, headers={"Range": "bytes=0-7"})
            if first_chunk_err:
                first_chunk_err = False
                raise OSError("connection reset mid-chunk")
            assert cr == "bytes 8-15/16"
            assert data == b"89ABCDEF"
            return _FakeHttpResponse(200, json_data={"id": "fid_resumed"})

    monkeypatch.setattr(remote_drive, "_requests", RangeResumeHttp())
    assert remote_drive.upload(big, "runs", chunk_mb=1, max_mb_s=0) == "fid_resumed"
    assert queried_status is True
    assert "bytes */16" in seen_ranges


def test_remote_drive_new_cli_subcommands(
    drive_token_env: Path, tmp_path: Path, monkeypatch, capsys
):
    monkeypatch.setattr(remote_drive, "read_bytes", lambda rp, max_mb_s=25.0: b"hello")
    assert remote_drive.main(["cat", "manifest.json"]) == 0
    assert capsys.readouterr().out == "hello"

    monkeypatch.setattr(
        remote_drive, "delete", lambda rp, permanent=False, missing_ok=False: not missing_ok
    )
    assert remote_drive.main(["rm", "old.bin", "--permanent"]) == 0
    assert capsys.readouterr().out.strip() == "deleted"
    assert remote_drive.main(["rm", "old.bin", "--missing-ok"]) == 0
    assert capsys.readouterr().out.strip() == "missing"

    monkeypatch.setattr(
        remote_drive,
        "upload_dir",
        lambda ld, rd, **_kw: ["id1", "id2"],
    )
    assert remote_drive.main(["upload-dir", str(tmp_path), "runs/b", "--verify-md5"]) == 0
    assert json.loads(capsys.readouterr().out) == ["id1", "id2"]
