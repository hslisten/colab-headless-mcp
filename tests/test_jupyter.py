"""Tests for path normalization, chunked upload, and streaming atomic download."""

from __future__ import annotations

import base64
import io
import json
import urllib.error
from pathlib import Path
from typing import Any

import pytest

from colab_headless_mcp import jupyter


class FakeClient:
    def get_connection_info(self, runtime_name: str) -> dict[str, str]:
        return {"url": "https://jupyter.invalid", "token": "secret_jupyter_tok"}


def test_normalize_remote_path_validates_and_anchors():
    assert jupyter.normalize_remote_path("foo/bar.bin") == "content/foo/bar.bin"
    assert jupyter.normalize_remote_path("content/foo.bin") == "content/foo.bin"
    assert jupyter.normalize_remote_path("/tmp/model.bin") == "tmp/model.bin"

    for bad in ("", "   ", "../etc/passwd", "/content/../../etc/shadow", "a\x00b"):
        with pytest.raises(ValueError, match="Invalid remote_path"):
            jupyter.normalize_remote_path(bad)


def test_upload_file_chunked_and_directory_creation(tmp_path: Path, monkeypatch):
    src = tmp_path / "blob.bin"
    payload = b"0123456789ABCDEF" * 4  # 64 bytes
    src.write_bytes(payload)

    calls: list[tuple[str, str, dict[str, Any] | None]] = []

    def fake_request(url: str, token: str, *, method: str = "GET", json_body=None, timeout_s=300):
        calls.append((method, url, json_body))
        return 201, b"{}"

    monkeypatch.setattr(jupyter, "_jupyter_request", fake_request)

    res = jupyter.upload_file(
        FakeClient(),  # type: ignore[arg-type]
        "runtimes/r1",
        str(src),
        "dir1/dir2/blob.bin",
        chunk_bytes=25,
    )
    assert res == {"ok": True, "remote_path": "/content/dir1/dir2/blob.bin", "bytes": 64}

    dir_calls = [c for c in calls if (c[2] or {}).get("type") == "directory"]
    assert [c[1].rsplit("/api/contents/", 1)[1] for c in dir_calls] == [
        "content",
        "content/dir1",
        "content/dir1/dir2",
    ]
    file_calls = [c for c in calls if (c[2] or {}).get("type") == "file"]
    assert [c[2]["chunk"] for c in file_calls] == [1, 2, -1]
    rebuilt = b"".join(base64.b64decode(c[2]["content"]) for c in file_calls)
    assert rebuilt == payload


def test_download_file_streams_atomically_and_cleans_part_on_error(tmp_path: Path, monkeypatch):
    dest = tmp_path / "out.bin"
    expected = b"chunk-one-" + b"chunk-two-" + b"chunk-three"

    class StreamResp:
        status = 200

        def __init__(self, data: bytes) -> None:
            self._bio = io.BytesIO(data)

        def read(self, n: int = -1) -> bytes:
            return self._bio.read(n)

        def __enter__(self) -> StreamResp:
            return self

        def __exit__(self, *_exc: object) -> None:
            return None

    monkeypatch.setattr(
        jupyter.urllib.request, "urlopen", lambda req, timeout=600: StreamResp(expected)
    )
    res = jupyter.download_file(
        FakeClient(),  # type: ignore[arg-type]
        "runtimes/r1",
        "/tmp/out.bin",
        str(dest),
        chunk_bytes=8,
    )
    assert res["ok"] is True
    assert res["via"] == "files"
    assert res["bytes"] == len(expected)
    assert dest.read_bytes() == expected
    assert not list(tmp_path.glob("*.part"))

    # Fallback to /api/contents when /files returns 404.
    dest2 = tmp_path / "fallback.bin"

    def fake_404(req, timeout=600):
        raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, io.BytesIO(b"nope"))

    monkeypatch.setattr(jupyter.urllib.request, "urlopen", fake_404)
    fallback_body = json.dumps(
        {"format": "base64", "content": base64.b64encode(b"via-contents").decode()}
    ).encode()
    monkeypatch.setattr(jupyter, "_jupyter_request", lambda url, token, **kw: (200, fallback_body))
    res2 = jupyter.download_file(
        FakeClient(),  # type: ignore[arg-type]
        "runtimes/r1",
        "fallback.bin",
        str(dest2),
    )
    assert res2["via"] == "contents"
    assert dest2.read_bytes() == b"via-contents"
    assert not list(tmp_path.glob("*.part"))


def test_list_kernels_list_dir_and_tail_range_handling(monkeypatch):
    def fake_request(url: str, token: str, *, method: str = "GET", json_body=None, timeout_s=300):
        if url.endswith("/api/kernels"):
            return 200, json.dumps(
                [
                    {
                        "id": "k1",
                        "name": "python3",
                        "execution_state": "busy",
                        "last_activity": "2026-12-07T01:00:00Z",
                        "connections": 1,
                    }
                ]
            ).encode()
        if "/api/contents/tmp/work" in url:
            return 200, json.dumps(
                {
                    "type": "directory",
                    "content": [
                        {"name": "b.txt", "path": "tmp/work/b.txt", "type": "file", "size": 10},
                        {"name": "sub", "path": "tmp/work/sub", "type": "directory", "size": None},
                    ],
                }
            ).encode()
        return 404, b"not found"

    monkeypatch.setattr(jupyter, "_jupyter_request", fake_request)
    kernels = jupyter.list_kernels(FakeClient(), "runtimes/r1")  # type: ignore[arg-type]
    assert kernels == [
        {
            "id": "k1",
            "name": "python3",
            "execution_state": "busy",
            "last_activity": "2026-12-07T01:00:00Z",
            "connections": 1,
        }
    ]

    listing = jupyter.list_remote_dir(FakeClient(), "runtimes/r1", "/tmp/work")  # type: ignore[arg-type]
    assert listing["count"] == 2
    assert listing["entries"][0]["name"] == "sub"
    assert listing["entries"][1]["name"] == "b.txt"

    class RangeResp:
        status = 206

        def __init__(self) -> None:
            self.headers = {"Content-Range": "bytes 90-99/100"}

        def read(self) -> bytes:
            return b"0123456789"

        def __enter__(self) -> RangeResp:
            return self

        def __exit__(self, *_exc: object) -> None:
            return None

    monkeypatch.setattr(jupyter.urllib.request, "urlopen", lambda req, timeout=30: RangeResp())
    tail = jupyter.tail_remote_file(
        FakeClient(),  # type: ignore[arg-type]
        "runtimes/r1",
        "/tmp/job.log",
        tail_bytes=10,
    )
    assert tail["total_bytes"] == 100
    assert tail["returned_bytes"] == 10
    assert tail["truncated"] is True
    assert tail["text"] == "0123456789"

    # 416 Range Not Satisfiable (e.g. empty file) falls back gracefully.
    def fake_416(req, timeout=30):
        raise urllib.error.HTTPError(
            req.full_url, 416, "Range Not Satisfiable", {}, io.BytesIO(b"")
        )

    monkeypatch.setattr(jupyter.urllib.request, "urlopen", fake_416)
    monkeypatch.setattr(
        jupyter,
        "_jupyter_request",
        lambda url, token, **kw: (200, json.dumps({"format": "text", "content": ""}).encode()),
    )
    empty_tail = jupyter.tail_remote_file(
        FakeClient(),  # type: ignore[arg-type]
        "runtimes/r1",
        "/tmp/empty.log",
        tail_bytes=64,
    )
    assert empty_tail["total_bytes"] == 0
    assert empty_tail["text"] == ""


def test_upload_and_download_directory_recursive(tmp_path: Path, monkeypatch):
    import os

    src_dir = tmp_path / "pkg"
    (src_dir / "sub").mkdir(parents=True)
    (src_dir / ".git").mkdir()
    (src_dir / "__pycache__").mkdir()
    (src_dir / "a.txt").write_bytes(b"hello")
    (src_dir / "sub" / "b.bin").write_bytes(b"world!")
    (src_dir / ".git" / "config").write_text("ignored", encoding="utf-8")
    (src_dir / "__pycache__" / "x.pyc").write_bytes(b"\x00\x01")

    uploaded: dict[str, bytes] = {}

    def fake_upload_req(
        url: str,
        token: str,
        *,
        method: str = "GET",
        json_body=None,
        timeout_s=300,
        retries: int = 3,
        _retry_delay_s: float = 0.5,
    ):
        if method == "PUT" and (json_body or {}).get("type") == "file":
            rel = url.rsplit("/api/contents/", 1)[1]
            uploaded[rel] = base64.b64decode(json_body["content"])
        return 201, b"{}"

    monkeypatch.setattr(jupyter, "_jupyter_request", fake_upload_req)
    res = jupyter.upload_directory(
        FakeClient(),  # type: ignore[arg-type]
        "runtimes/r1",
        str(src_dir),
        "remote_pkg",
    )
    assert res == {
        "ok": True,
        "remote_path": "/content/remote_pkg",
        "files": 2,
        "skipped": 2,
        "bytes": 11,
        "concurrency": 4,
    }
    assert uploaded == {
        "content/remote_pkg/a.txt": b"hello",
        "content/remote_pkg/sub/b.bin": b"world!",
    }

    # Passing exclude=[] disables default excludes.
    uploaded_all: dict[str, bytes] = {}

    def fake_upload_all(
        url: str, token: str, *, method: str = "GET", json_body=None, timeout_s=300, **_kw
    ):
        if method == "PUT" and (json_body or {}).get("type") == "file":
            rel = url.rsplit("/api/contents/", 1)[1]
            uploaded_all[rel] = base64.b64decode(json_body["content"])
        return 201, b"{}"

    monkeypatch.setattr(jupyter, "_jupyter_request", fake_upload_all)
    res_all = jupyter.upload_directory(
        FakeClient(),  # type: ignore[arg-type]
        "runtimes/r1",
        str(src_dir),
        "remote_pkg",
        exclude=[],
    )
    assert res_all["files"] == 4
    assert res_all["skipped"] == 0

    # Symlink escaping source root must be rejected (POSIX).
    if os.name == "posix":
        outside = tmp_path / "outside.txt"
        outside.write_text("secret", encoding="utf-8")
        (src_dir / "escape.txt").symlink_to(outside)
        with pytest.raises(ValueError, match="symlink outside source root"):
            jupyter.upload_directory(
                FakeClient(),  # type: ignore[arg-type]
                "runtimes/r1",
                str(src_dir),
                "remote_pkg",
            )

    # Recursive directory download via Contents + Files.
    tree = {
        "content/remote_pkg": {
            "type": "directory",
            "content": [
                {"name": "a.txt", "type": "file"},
                {"name": "sub", "type": "directory"},
            ],
        },
        "content/remote_pkg/sub": {
            "type": "directory",
            "content": [{"name": "b.bin", "type": "file"}],
        },
    }

    def fake_dl_req(url: str, token: str, *, method: str = "GET", json_body=None, timeout_s=300):
        rel = url.rsplit("/api/contents/", 1)[1].split("?", 1)[0]
        if rel in tree:
            return 200, json.dumps(tree[rel]).encode()
        return 404, b"missing"

    class FileResp:
        status = 200

        def __init__(self, data: bytes) -> None:
            self._bio = io.BytesIO(data)

        def read(self, n: int = -1) -> bytes:
            return self._bio.read(n)

        def __enter__(self) -> FileResp:
            return self

        def __exit__(self, *_exc: object) -> None:
            return None

    monkeypatch.setattr(jupyter, "_jupyter_request", fake_dl_req)
    monkeypatch.setattr(
        jupyter.urllib.request,
        "urlopen",
        lambda req, timeout=600: FileResp(uploaded[req.full_url.rsplit("/files/", 1)[1]]),
    )
    dest_dir = tmp_path / "downloaded"
    dl = jupyter.download_directory(
        FakeClient(),  # type: ignore[arg-type]
        "runtimes/r1",
        "remote_pkg",
        str(dest_dir),
    )
    assert dl["ok"] is True
    assert dl["files"] == 2
    assert dl["bytes"] == 11
    assert (dest_dir / "a.txt").read_bytes() == b"hello"
    assert (dest_dir / "sub" / "b.bin").read_bytes() == b"world!"


def test_interrupt_restart_kernel_and_read_remote_range(monkeypatch):
    calls: list[tuple[str, str]] = []

    def fake_req(url: str, token: str, *, method: str = "GET", **_kw):
        calls.append((method, url))
        if url.endswith("/api/kernels"):
            return 200, json.dumps(
                [
                    {"id": "k-idle", "execution_state": "idle"},
                    {"id": "k-busy", "execution_state": "busy"},
                ]
            ).encode()
        if url.endswith("/api/sessions"):
            return 200, b"[]"
        if url.endswith("/interrupt"):
            return 204, b""
        if url.endswith("/restart"):
            return 200, b"{}"
        return 404, b"not found"

    monkeypatch.setattr(jupyter, "_jupyter_request", fake_req)

    # Interrupt prefers busy kernel automatically.
    inter = jupyter.interrupt_kernel(FakeClient(), "runtimes/r1")  # type: ignore[arg-type]
    assert inter["ok"] is True
    assert inter["kernel_id"] == "k-busy"

    # Restart targets explicit kernel_id.
    rest = jupyter.restart_kernel(
        FakeClient(),  # type: ignore[arg-type]
        "runtimes/r1",
        kernel_id="k-idle",
    )
    assert rest["ok"] is True
    assert rest["kernel_id"] == "k-idle"

    with pytest.raises(ValueError, match="Invalid kernel_id"):
        jupyter.interrupt_kernel(
            FakeClient(),  # type: ignore[arg-type]
            "runtimes/r1",
            kernel_id="../bad",
        )

    # Incremental forward range read (206 then 416 at EOF).
    class PartialResp:
        status = 206

        def __init__(self, chunk: bytes, total: int, start: int) -> None:
            self._chunk = chunk
            self.headers = {"Content-Range": f"bytes {start}-{start + len(chunk) - 1}/{total}"}

        def read(self) -> bytes:
            return self._chunk

        def __enter__(self) -> PartialResp:
            return self

        def __exit__(self, *_exc: object) -> None:
            return None

    monkeypatch.setattr(
        jupyter.urllib.request,
        "urlopen",
        lambda req, timeout=30: PartialResp(b"line2\n", total=12, start=6),
    )
    chunk = jupyter.read_remote_range(
        FakeClient(),  # type: ignore[arg-type]
        "runtimes/r1",
        "/tmp/job.log",
        offset=6,
        max_bytes=16,
    )
    assert chunk["offset"] == 6
    assert chunk["next_offset"] == 12
    assert chunk["eof"] is True
    assert chunk["text"] == "line2\n"

    def fake_eof_416(req, timeout=30):
        raise urllib.error.HTTPError(
            req.full_url,
            416,
            "Range Not Satisfiable",
            {"Content-Range": "bytes */12"},
            io.BytesIO(),
        )

    monkeypatch.setattr(jupyter.urllib.request, "urlopen", fake_eof_416)
    at_eof = jupyter.read_remote_range(
        FakeClient(),  # type: ignore[arg-type]
        "runtimes/r1",
        "/tmp/job.log",
        offset=12,
        max_bytes=16,
    )
    assert at_eof["returned_bytes"] == 0
    assert at_eof["next_offset"] == 12
    assert at_eof["eof"] is True


def test_jupyter_request_retries_on_transient_502(monkeypatch):
    monkeypatch.setattr(jupyter.time, "sleep", lambda _s: None)
    attempts = 0

    class OkResp:
        status = 200

        def read(self) -> bytes:
            return b'{"ok":true}'

        def __enter__(self) -> OkResp:
            return self

        def __exit__(self, *_exc: object) -> None:
            return None

    def flaky_urlopen(req, timeout=30):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise urllib.error.HTTPError(
                req.full_url, 502, "Bad Gateway", {}, io.BytesIO(b"upstream 502")
            )
        return OkResp()

    monkeypatch.setattr(jupyter.urllib.request, "urlopen", flaky_urlopen)
    status, body = jupyter._jupyter_request("https://jupyter.invalid/api/kernels", "tok")
    assert status == 200
    assert body == b'{"ok":true}'
    assert attempts == 2


def test_read_and_tail_recover_from_timeout_and_401_by_refreshing_proxy_conn(monkeypatch):
    monkeypatch.setattr(jupyter.time, "sleep", lambda _s: None)

    class RefreshingClient:
        def __init__(self) -> None:
            self.version = 1
            self.forced = 0

        def get_connection_info(
            self, runtime_name: str, *, force_refresh: bool = False
        ) -> dict[str, str]:
            if force_refresh:
                self.forced += 1
                self.version += 1
            return {"url": "https://jupyter.invalid", "token": f"tok_v{self.version}"}

    class OkResp:
        def __init__(self, status: int, body: bytes, headers: dict[str, str] | None = None) -> None:
            self.status = status
            self._body = body
            self.headers = headers or {}

        def read(self) -> bytes:
            return self._body

        def __enter__(self) -> OkResp:
            return self

        def __exit__(self, *_exc: object) -> None:
            return None

    client = RefreshingClient()
    seen_tokens: list[str] = []

    def timeout_then_ok(req, timeout=30):
        seen_tokens.append(req.headers["X-colab-runtime-proxy-token"])
        if len(seen_tokens) == 1:
            raise TimeoutError("The read operation timed out")
        return OkResp(200, b'{"status":"running"}')

    monkeypatch.setattr(jupyter.urllib.request, "urlopen", timeout_then_ok)
    raw = jupyter.read_remote_bytes(
        client,  # type: ignore[arg-type]
        "runtimes/r1",
        "/tmp/colab-jobs/j1/meta.json",
        _retry_delay_s=0.0,
    )
    assert raw == b'{"status":"running"}'
    assert client.forced == 1
    assert seen_tokens == ["tok_v1", "tok_v2"]

    # 401 stale proxy JWT on tail_remote_file refreshes conn and succeeds.
    tail_tokens: list[str] = []

    def auth_fail_then_ok(req, timeout=30):
        tail_tokens.append(req.headers["X-colab-runtime-proxy-token"])
        if len(tail_tokens) == 1:
            raise urllib.error.HTTPError(req.full_url, 401, "Unauthorized", {}, io.BytesIO(b""))
        return OkResp(206, b"tail-ok", {"Content-Range": "bytes 0-6/7"})

    monkeypatch.setattr(jupyter.urllib.request, "urlopen", auth_fail_then_ok)
    tail = jupyter.tail_remote_file(
        client,  # type: ignore[arg-type]
        "runtimes/r1",
        "/tmp/colab-jobs/j1/output.log",
        tail_bytes=64,
        _retry_delay_s=0.0,
    )
    assert tail["text"] == "tail-ok"
    assert client.forced == 2
    assert tail_tokens == ["tok_v2", "tok_v3"]


def test_pack_directory_tar_gz_and_safe_unpack_code(tmp_path: Path):
    import ast
    import os
    import subprocess
    import sys

    src = tmp_path / "src_repo"
    (src / "pkg").mkdir(parents=True)
    (src / ".git").mkdir()
    (src / "pkg" / "mod.py").write_bytes(b"VALUE = 42\n")
    (src / ".git" / "HEAD").write_bytes(b"ref: refs/heads/main\n")

    archive_path, files_count, skipped_count, raw_bytes = jupyter.pack_directory_tar_gz(str(src))
    try:
        assert archive_path.is_file()
        assert files_count == 1
        assert skipped_count == 1
        assert raw_bytes == len(b"VALUE = 42\n")

        unpack_code = jupyter.build_unpack_tar_code("/tmp/test.tar.gz", "/tmp/extracted")
        ast.parse(unpack_code)
        assert "Tar path traversal blocked" in unpack_code

        if os.name == "posix":
            dest = tmp_path / "extracted"
            local_unpack = jupyter.build_unpack_tar_code(str(archive_path), str(dest))
            ast.parse(local_unpack)
            proc = subprocess.run(
                [sys.executable, "-c", local_unpack],
                check=True,
                capture_output=True,
                text=True,
                timeout=10,
            )
            assert "UNPACK_OK" in proc.stdout
            assert (dest / "pkg" / "mod.py").read_bytes() == b"VALUE = 42\n"
            assert not (dest / ".git").exists()
            assert not archive_path.exists()
    finally:
        archive_path.unlink(missing_ok=True)


def test_os_walk_prunes_artifacts_and_secret_files_and_appends_excludes(tmp_path: Path):
    src = tmp_path / "proj"
    (src / "target" / "release").mkdir(parents=True)
    (src / "build").mkdir()
    (src / "dist").mkdir()
    (src / "src").mkdir()
    (src / "src" / "main.py").write_text("print(1)\n", encoding="utf-8")
    (src / "src" / "debug.log").write_text("log\n", encoding="utf-8")
    (src / "target" / "release" / "huge.bin").write_bytes(b"0" * 16)
    (src / "build" / "out.o").write_bytes(b"o")
    (src / "dist" / "pkg.whl").write_bytes(b"w")
    (src / ".env").write_text("SECRET=1\n", encoding="utf-8")
    (src / ".env.local").write_text("SECRET=2\n", encoding="utf-8")
    (src / "client_secret_123.json").write_text("{}\n", encoding="utf-8")
    (src / "colab_oauth.json").write_text("{}\n", encoding="utf-8")
    (src / "drive_token.json").write_text("{}\n", encoding="utf-8")
    (src / "id.pem").write_text("pem\n", encoding="utf-8")
    (src / "server.key").write_text("key\n", encoding="utf-8")

    # Passing exclude=["*.log"] APPENDS to defaults (still excludes target/.env/secrets).
    patterns = jupyter.resolve_upload_excludes(["*.log"])
    files, _skipped = jupyter._collect_directory_files(src, patterns)
    assert [rel for _, rel in files] == ["src/main.py"]

    # Explicit use_default_excludes=False disables built-in exclusions.
    no_def = jupyter.resolve_upload_excludes(["*.log"], use_default_excludes=False)
    all_files, _ = jupyter._collect_directory_files(src, no_def)
    rels = {rel for _, rel in all_files}
    assert ".env" in rels
    assert "target/release/huge.bin" in rels
    assert "src/debug.log" not in rels


def test_transfer_401_refresh_and_content_length_truncation_check(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(jupyter.time, "sleep", lambda _s: None)

    class RefreshClient:
        def __init__(self) -> None:
            self.ver = 1
            self.refreshes = 0

        def get_connection_info(
            self, runtime_name: str, *, force_refresh: bool = False
        ) -> dict[str, str]:
            if force_refresh:
                self.refreshes += 1
                self.ver += 1
            return {"url": "https://jupyter.invalid", "token": f"jwt_v{self.ver}"}

    # upload_file recovers from 401 by refreshing proxy JWT.
    src = tmp_path / "f.bin"
    src.write_bytes(b"hello")
    seen_up: list[str] = []

    def flaky_up(url, token, **kw):
        seen_up.append(token)
        if token == "jwt_v1" and kw.get("json_body", {}).get("type") == "file":
            return 401, b"expired"
        return 201, b"{}"

    monkeypatch.setattr(jupyter, "_jupyter_request", flaky_up)
    client = RefreshClient()
    res = jupyter.upload_file(client, "runtimes/r1", str(src), "/tmp/f.bin")  # type: ignore[arg-type]
    assert res["ok"] is True
    assert client.refreshes == 1
    assert "jwt_v2" in seen_up

    # download_file rejects truncated stream (Content-Length mismatch) and retries cleanly.
    dl_attempts = 0

    class TruncResp:
        def __init__(self, data: bytes, total: int) -> None:
            self.status = 200
            self.headers = {"Content-Length": str(total)}
            self._bio = io.BytesIO(data)

        def read(self, n: int = -1) -> bytes:
            return self._bio.read(n)

        def __enter__(self) -> TruncResp:
            return self

        def __exit__(self, *_exc: object) -> None:
            return None

    def flaky_dl(req, timeout=600):
        nonlocal dl_attempts
        dl_attempts += 1
        if dl_attempts == 1:
            return TruncResp(b"hel", total=5)
        return TruncResp(b"hello", total=5)

    monkeypatch.setattr(jupyter.urllib.request, "urlopen", flaky_dl)
    dest = tmp_path / "dl.bin"
    dl_res = jupyter.download_file(client, "runtimes/r1", "/tmp/f.bin", str(dest))  # type: ignore[arg-type]
    assert dl_res["bytes"] == 5
    assert dest.read_bytes() == b"hello"
    assert dl_attempts == 2

    # delete_remote_file refreshes on 401 and ignores 404.
    del_tokens: list[str] = []

    def flaky_del(url, token, method="GET", **kw):
        del_tokens.append(token)
        if len(del_tokens) == 1:
            return 401, b"stale"
        return 404, b"missing"

    monkeypatch.setattr(jupyter, "_jupyter_request", flaky_del)
    assert jupyter.delete_remote_file(client, "runtimes/r1", "/tmp/tmp.tar.gz") is False  # type: ignore[arg-type]
    assert del_tokens == ["jwt_v2", "jwt_v3"]


def test_build_pack_tar_code_and_unpack_tar_gz_safe_blocks_links(tmp_path: Path):
    import ast
    import os
    import subprocess
    import sys
    import tarfile

    code = jupyter.build_pack_tar_code("/tmp/src", "/tmp/out.tar.gz")
    ast.parse(code)

    # Malicious tar with symlink must be rejected.
    bad_tar = tmp_path / "bad.tar.gz"
    with tarfile.open(bad_tar, "w:gz") as tf:
        info = tarfile.TarInfo("evil_link")
        info.type = tarfile.SYMTYPE
        info.linkname = "/etc/passwd"
        tf.addfile(info)
    with pytest.raises(ValueError, match="Unsafe tar member"):
        jupyter.unpack_tar_gz_safe(bad_tar, tmp_path / "out_bad")

    # Path traversal tar member must be rejected.
    trav_tar = tmp_path / "trav.tar.gz"
    with tarfile.open(trav_tar, "w:gz") as tf:
        info = tarfile.TarInfo("../escape.txt")
        data = b"nope"
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))
    with pytest.raises(ValueError, match="Tar path traversal blocked"):
        jupyter.unpack_tar_gz_safe(trav_tar, tmp_path / "out_trav")

    if os.name == "posix":
        src = tmp_path / "rsrc"
        (src / "sub").mkdir(parents=True)
        (src / "sub" / "a.txt").write_bytes(b"packed-ok")
        tar_out = tmp_path / "pack.tar.gz"
        local_pack = jupyter.build_pack_tar_code(str(src), str(tar_out))
        proc = subprocess.run(
            [sys.executable, "-c", local_pack],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
        meta = json.loads(proc.stdout.strip())
        assert meta["files"] == 1
        dest = tmp_path / "unpacked"
        assert jupyter.unpack_tar_gz_safe(tar_out, dest) == 1
        assert (dest / "sub" / "a.txt").read_bytes() == b"packed-ok"


def test_held_sessions_skipped_by_interrupt_restart_and_idle_cleanup(monkeypatch):
    listings = {
        "/api/kernels": [
            {"id": "k-held", "execution_state": "busy"},
            {"id": "k-main", "execution_state": "idle"},
        ],
        "/api/sessions": [
            {
                "id": "s-held-busy",
                "name": "held-0a1b2c",
                "kernel": {"id": "k-held", "execution_state": "busy"},
            },
            {
                "id": "s-held-idle",
                "name": "held-done12",
                "kernel": {"id": "k-done", "execution_state": "idle"},
            },
            {
                "id": "s-held-err",
                "name": "held-err123",
                "kernel": {"id": "k-err", "execution_state": "idle"},
            },
            {
                "id": "s-main",
                "name": "s-4711",
                "kernel": {"id": "k-main", "execution_state": "idle"},
            },
        ],
    }
    deletes: list[str] = []

    def fake_request(
        url: str, _token: str, *, method: str = "GET", **_kw: Any
    ) -> tuple[int, bytes]:
        if method == "DELETE":
            deletes.append(url)
            if url.endswith("/s-held-err"):
                raise RuntimeError("transient delete error")
            return 204, b""
        for path, listing in listings.items():
            if url.endswith(path):
                return 200, json.dumps(listing).encode()
        return 200, b"{}"

    monkeypatch.setattr(jupyter, "_jupyter_request", fake_request)
    client: Any = FakeClient()
    assert jupyter.held_kernel_ids(client, "runtimes/r1") == {"k-held", "k-done", "k-err"}
    assert jupyter.interrupt_kernel(client, "runtimes/r1")["kernel_id"] == "k-main"
    assert jupyter.restart_kernel(client, "runtimes/r1")["kernel_id"] == "k-main"
    explicit = jupyter.interrupt_kernel(client, "runtimes/r1", kernel_id="k-held")
    assert explicit["kernel_id"] == "k-held"

    deleted = jupyter.cleanup_idle_held_sessions(client, "runtimes/r1")
    assert deleted == ["s-held-idle"]
    assert len(deletes) == 2
    assert any(url.endswith("/api/sessions/s-held-idle") for url in deletes)
    assert any(url.endswith("/api/sessions/s-held-err") for url in deletes)
