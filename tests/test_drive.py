"""Tests for rclone remote validation, ephemeral access-token minting, and bootstrap code."""

from __future__ import annotations

import ast
import json
import subprocess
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


def test_mint_ephemeral_rclone_token_strips_refresh_token_and_preserves_shared_drive(
    tmp_path: Path, monkeypatch
):
    conf = tmp_path / "rclone.conf"
    token_obj = {
        "access_token": "ya29.short_lived_only_1234567890",
        "refresh_token": "1//must_never_leave_local_machine_987654",
        "token_type": "Bearer",
        "expiry": "2026-12-06T16:00:00Z",
    }
    conf.write_text(
        f"[gdrive]\ntype = drive\nscope = drive\nclient_secret = top_secret\n"
        f"team_drive = 0ASharedDriveID\nroot_folder_id = 1FolderID\n"
        f"token = {json.dumps(token_obj)}\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(drive.subprocess, "run", lambda *a, **kw: None)
    cfg = drive.mint_ephemeral_rclone_token("gdrive", conf)
    parsed = json.loads(cfg.sanitized_token)

    assert cfg.scope == "drive"
    assert cfg.raw_access_token == "ya29.short_lived_only_1234567890"
    assert cfg.team_drive == "0ASharedDriveID"
    assert cfg.root_folder_id == "1FolderID"
    assert parsed["access_token"] == cfg.raw_access_token
    assert "refresh_token" not in parsed
    assert "must_never_leave_local_machine" not in cfg.sanitized_token
    assert "top_secret" not in cfg.sanitized_token


def test_resolve_rclone_conf_falls_back_to_rclone_config_file(tmp_path: Path, monkeypatch):
    discovered = tmp_path / "alt_rclone.conf"
    discovered.write_text("[gdrive]\ntype = drive\n", encoding="utf-8")

    def fake_run(cmd, **kw):
        assert cmd == ["rclone", "config", "file"]
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout=f"Configuration file is stored at:\n{discovered}\n",
            stderr="",
        )

    monkeypatch.setattr(drive.subprocess, "run", fake_run)
    assert drive.resolve_rclone_conf(tmp_path / "nonexistent.conf") == discovered


def test_bootstrap_code_is_valid_python_with_versioned_sha256_and_shm_ram_config():
    code = drive.build_drive_bootstrap_code(
        "my-drive",
        '{"access_token":"tok"}',
        "drive",
        team_drive="0ASharedDriveID",
        root_folder_id="1FolderID",
    )
    ast.parse(code)
    assert "downloads.rclone.org/version.txt" in code
    assert "SHA256SUMS" in code
    assert "hashlib.sha256" in code
    assert drive.EPHEMERAL_SHM_RCLONE_CONF in code
    assert "0o600" in code
    assert "RCLONE_CONFIG_MY_DRIVE_TOKEN" in code
    assert "RCLONE_CONFIG_MY_DRIVE_TEAM_DRIVE" in code
    assert "RCLONE_CONFIG_MY_DRIVE_ROOT_FOLDER_ID" in code
