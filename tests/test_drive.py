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
        "[gdrive]\ntype = drive\nscope = drive\n"
        "client_id = custom-client-id.apps.googleusercontent.com\n"
        "client_secret = top_secret\n"
        f"team_drive = 0ASharedDriveID\nroot_folder_id = 1FolderID\n"
        f"token = {json.dumps(token_obj)}\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(drive.subprocess, "run", lambda *a, **kw: None)
    cfg = drive.mint_ephemeral_rclone_token("gdrive", conf)
    parsed = json.loads(cfg.sanitized_token)

    assert cfg.scope == "drive"
    assert cfg.client_id == "custom-client-id.apps.googleusercontent.com"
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
        client_id="my-app.apps.googleusercontent.com",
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
    assert "RCLONE_CONFIG_MY_DRIVE_CLIENT_ID" in code
    assert "my-app.apps.googleusercontent.com" in code
    assert "client_secret" not in code
    assert "RCLONE_CONFIG_MY_DRIVE_TEAM_DRIVE" in code
    assert "RCLONE_CONFIG_MY_DRIVE_ROOT_FOLDER_ID" in code
    assert "rclone" in code and "'about'" in code

    fast_code = drive.build_drive_bootstrap_code(
        "my-drive",
        '{"access_token":"tok"}',
        "drive",
        verify_quota=False,
    )
    ast.parse(fast_code)
    assert "'about'" not in fast_code
    assert "print('OK')" in fast_code


def test_parse_rclone_expiry_handles_nanoseconds_and_tz():
    import datetime as dt

    now = dt.datetime(2026, 12, 8, 12, 0, 0, tzinfo=dt.timezone.utc)
    # 2026-12-08T20:05:39.251934233+08:00 == 12:05:39.251934 UTC -> 339s remaining.
    ttl = drive.token_ttl_seconds("2026-12-08T20:05:39.251934233+08:00", now=now)
    assert ttl == 339
    assert drive.token_ttl_seconds("2026-12-08T13:00:00Z", now=now) == 3600
    assert drive.token_ttl_seconds("not-a-timestamp", now=now) is None


def test_mint_reuses_fresh_cached_token_and_force_mints_when_below_min_ttl(
    tmp_path: Path, monkeypatch
):
    import configparser
    import datetime as dt

    now = dt.datetime(2026, 12, 8, 12, 0, 0, tzinfo=dt.timezone.utc)
    conf = tmp_path / "rclone.conf"
    # 55 minutes left -> should reuse without calling rclone when min_ttl_seconds=2400.
    fresh_tok = {
        "access_token": "ya29.still_fresh_tok",
        "refresh_token": "1//local_only_refresh",
        "token_type": "Bearer",
        "expiry": "2026-12-08T12:55:00Z",
    }
    conf.write_text(
        f"[gdrive]\ntype = drive\nscope = drive\ntoken = {json.dumps(fresh_tok)}\n",
        encoding="utf-8",
    )

    def fail_if_called(*_a, **_kw):
        raise AssertionError("rclone should not be invoked when cached token has >= min_ttl")

    monkeypatch.setattr(drive.subprocess, "run", fail_if_called)
    reused = drive.mint_ephemeral_rclone_token("gdrive", conf, min_ttl_seconds=2400, now=now)
    assert reused.raw_access_token == "ya29.still_fresh_tok"
    assert reused.ttl_seconds == 3300
    assert reused.refreshed is False

    # Now simulate a token with only 7 minutes left (420s < 2400s): must force-mint via isolated
    # temp config with backdated expiry without mutating the user's real rclone.conf!
    stale_tok = {
        "access_token": "ya29.only_7_min_left",
        "refresh_token": "1//local_only_refresh",
        "token_type": "Bearer",
        "expiry": "2026-12-08T12:07:00Z",
    }
    original_text = f"[gdrive]\ntype = drive\nscope = drive\ntoken = {json.dumps(stale_tok)}\n"
    conf.write_text(original_text, encoding="utf-8")

    observed_cmds: list[list[str]] = []

    def fake_force_mint(cmd, **kw):
        observed_cmds.append(list(cmd))
        assert "--config" in cmd
        tmp_conf = Path(cmd[cmd.index("--config") + 1])
        assert tmp_conf != conf
        cp = configparser.ConfigParser(interpolation=None)
        cp.read(tmp_conf, encoding="utf-8")
        written_tok = json.loads(cp["gdrive"]["token"])
        assert written_tok["expiry"] == "1970-01-01T00:00:00Z"
        assert written_tok["refresh_token"] == "1//local_only_refresh"

        # Simulate rclone minting a fresh 60m access token into tmp_conf.
        written_tok["access_token"] = "ya29.brand_new_60m_tok"
        written_tok["expiry"] = "2026-12-08T13:00:00Z"
        cp["gdrive"]["token"] = json.dumps(written_tok)
        with tmp_conf.open("w", encoding="utf-8") as fh:
            cp.write(fh)
        return subprocess.CompletedProcess(
            cmd, 0, stdout="Total: 20 TiB\nFree: 17 TiB\n", stderr=""
        )

    monkeypatch.setattr(drive.subprocess, "run", fake_force_mint)
    minted = drive.mint_ephemeral_rclone_token("gdrive", conf, min_ttl_seconds=2400, now=now)
    assert len(observed_cmds) == 1
    assert minted.raw_access_token == "ya29.brand_new_60m_tok"
    assert minted.expiry == "2026-12-08T13:00:00Z"
    assert minted.ttl_seconds == 3600
    assert minted.refreshed is True
    assert "Total: 20 TiB" in minted.local_drive_quota
    assert "1//local_only_refresh" not in minted.sanitized_token
    # Real user rclone.conf must remain untouched.
    assert conf.read_text(encoding="utf-8") == original_text
