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
