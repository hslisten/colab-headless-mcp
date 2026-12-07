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
    src_dir = tmp_path / "pkg"
    (src_dir / "sub").mkdir(parents=True)
    (src_dir / "a.txt").write_bytes(b"hello")
    (src_dir / "sub" / "b.bin").write_bytes(b"world!")

    uploaded: dict[str, bytes] = {}

    def fake_upload_req(
        url: str, token: str, *, method: str = "GET", json_body=None, timeout_s=300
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
    assert res == {"ok": True, "remote_path": "/content/remote_pkg", "files": 2, "bytes": 11}
    assert uploaded == {
        "content/remote_pkg/a.txt": b"hello",
        "content/remote_pkg/sub/b.bin": b"world!",
    }

    # Symlink escaping source root must be rejected.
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
