"""Tests for OAuth PKCE callback resilience, token caching, and 0600 storage."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from colab_headless_mcp import auth
from colab_headless_mcp.config import Settings


def test_pkce_pair_matches_rfc7636_s256():
    verifier, challenge = auth.pkce_pair()
    expected = (
        base64.urlsafe_b64encode(hashlib.sha256(verifier.encode("ascii")).digest())
        .rstrip(b"=")
        .decode("ascii")
    )
    assert challenge == expected
    assert len(verifier) >= 43


def test_write_private_json_sets_0600_mode(tmp_path: Path):
    target = tmp_path / "nested" / "cred.json"
    auth.write_private_json(target, {"secret": "value"})
    assert json.loads(target.read_text(encoding="utf-8")) == {"secret": "value"}
    if os.name == "posix":
        assert (target.stat().st_mode & 0o777) == 0o600


def test_oauth_callback_ignores_favicon_and_captures_real_code():
    state = "nonce-12345"
    server, ready, captured = auth.capture_oauth_callback(state, timeout_s=5.0)
    port = server.server_address[1]

    def _client_flow() -> None:
        # Simulate browser sending /favicon.ico BEFORE the OAuth redirect.
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/favicon.ico", timeout=5) as resp:
            assert resp.status == 204
        with urllib.request.urlopen(
            f"http://127.0.0.1:{port}/?code=auth_code_xyz&state={state}",
            timeout=5,
        ) as resp:
            assert resp.status == 200

    worker = threading.Thread(target=_client_flow, daemon=True)
    worker.start()
    try:
        assert auth.wait_for_oauth_callback(server, ready, timeout_s=5.0) is True
        worker.join(timeout=5.0)
    finally:
        server.server_close()

    assert captured == {"code": "auth_code_xyz", "state": state}


def test_token_manager_refresh_cache_invalidation_and_redaction(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("COLAB_ACCESS_TOKEN", raising=False)
    monkeypatch.delenv("COLAB_PROJECT", raising=False)
    settings = Settings.from_env(config_dir=tmp_path)
    settings = Settings(
        endpoint=settings.endpoint,
        config_dir=tmp_path,
        oauth_file=tmp_path / "colab_oauth.json",
        state_file=tmp_path / "state.json",
        state_lock_file=tmp_path / "state.lock",
        gcloud_adc_file=tmp_path / "missing_adc.json",
        rclone_conf_file=tmp_path / "rclone.conf",
    )

    manager = auth.TokenManager(settings)
    with pytest.raises(auth.ColabSetupError):
        manager.get_auth()

    auth.write_private_json(
        settings.oauth_file,
        {
            "type": "authorized_user",
            "client_id": "cid",
            "client_secret": "super_client_secret",
            "refresh_token": "1//super_refresh_token_123456",
            "quota_project_id": "my-gcp-project",
        },
    )

    calls = 0

    class FakeResp:
        def __init__(self, body: bytes) -> None:
            self._body = body

        def read(self) -> bytes:
            return self._body

        def __enter__(self) -> FakeResp:
            return self

        def __exit__(self, *_exc: object) -> None:
            return None

    def fake_urlopen(req, timeout=30):
        nonlocal calls
        calls += 1
        return FakeResp(
            json.dumps({"access_token": f"ya29.token_{calls}", "expires_in": 3600}).encode()
        )

    monkeypatch.setattr(auth.urllib.request, "urlopen", fake_urlopen)

    tok1, proj1 = manager.get_auth()
    tok2, proj2 = manager.get_auth()
    assert tok1 == tok2 == "ya29.token_1"
    assert proj1 == proj2 == "my-gcp-project"
    assert calls == 1

    manager.invalidate()
    tok3, _ = manager.get_auth()
    assert tok3 == "ya29.token_2"
    assert calls == 2

    def fake_error(req, timeout=30):
        raise urllib.error.HTTPError(
            req.full_url,
            400,
            "Bad Request",
            {},
            io.BytesIO(b"error for super_client_secret and 1//super_refresh_token_123456"),
        )

    monkeypatch.setattr(auth.urllib.request, "urlopen", fake_error)
    manager.invalidate()
    with pytest.raises(RuntimeError) as exc_info:
        manager.get_auth()
    assert "super_client_secret" not in str(exc_info.value)
    assert "1//super_refresh_token_123456" not in str(exc_info.value)
