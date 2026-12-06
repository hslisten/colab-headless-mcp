"""Tests for rclone remote validation, ephemeral access-token minting, and bootstrap code."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from colab_headless_mcp import drive


def test_validate_remote_name_blocks_injection_payloads():
    assert drive.validate_remote_name("gdrive") == "gdrive"
    assert drive.validate_remote_name("my_drive-01") == "my_drive-01"

    bad_inputs = [
        "",
        "-leading-dash",
        'gdrive"; import os; os.system("id")',
        "gdrive\nimport os",
        "gdrive:bucket",
        "../secret",
        "remote with space",
    ]
    for payload in bad_inputs:
        with pytest.raises(ValueError, match="Invalid rclone remote"):
            drive.validate_remote_name(payload)


def test_mint_ephemeral_rclone_token_strips_refresh_token(tmp_path: Path, monkeypatch):
    conf = tmp_path / "rclone.conf"
    token_obj = {
        "access_token": "ya29.short_lived_only_1234567890",
        "refresh_token": "1//must_never_leave_local_machine_987654",
        "token_type": "Bearer",
        "expiry": "2026-12-06T16:00:00Z",
    }
    conf.write_text(
        f"[gdrive]\ntype = drive\nscope = drive\nclient_secret = top_secret\n"
        f"token = {json.dumps(token_obj)}\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(drive.subprocess, "run", lambda *a, **kw: None)
    sanitized, scope, raw_token = drive.mint_ephemeral_rclone_token("gdrive", conf)
    parsed = json.loads(sanitized)

    assert scope == "drive"
    assert raw_token == "ya29.short_lived_only_1234567890"
    assert parsed["access_token"] == raw_token
    assert "refresh_token" not in parsed
    assert "must_never_leave_local_machine" not in sanitized
    assert "top_secret" not in sanitized


def test_bootstrap_code_is_valid_python_with_sha256_verification():
    code = drive.build_drive_bootstrap_code("my-drive", '{"access_token":"tok"}', "drive")
    ast.parse(code)
    assert "SHA256SUMS" in code
    assert "hashlib.sha256" in code
    assert "RCLONE_CONFIG_MY_DRIVE_TOKEN" in code
