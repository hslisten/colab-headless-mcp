"""Tests for cross-session persistent lifecycle daemon and state-file policies."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

from colab_headless_mcp import cli, daemon, jobs
from colab_headless_mcp.config import Settings
from colab_headless_mcp.state import (
    StateStore,
    describe_persisted_lifecycle,
    has_active_lifecycle_policies,
)
from colab_headless_mcp.tools import ColabService


class _DaemonFakeClient:
    def __init__(self) -> None:
        self.deleted: list[str] = []
        self.fail_delete_count = 0

    def get_connection_info(self, runtime_name: str) -> dict[str, str]:
        return {"url": "https://jupyter.invalid", "token": "tok"}

    def call_tool(
        self, name: str, arguments: dict[str, Any] | None = None, *, timeout_s: int = 660
    ):
        args = dict(arguments or {})
        if name == "delete_runtime":
            if self.fail_delete_count > 0:
                self.fail_delete_count -= 1
                raise RuntimeError("HTTP 503 temporary outage")
            self.deleted.append(str(args["name"]))
            return {"text": "deleted", "structured": None, "is_error": False}
        return {"text": "", "structured": {}, "is_error": False}


def test_persisted_lifecycle_helpers_and_daemon_run_once(tmp_path: Path, monkeypatch):
    settings = Settings.from_env(config_dir=tmp_path)
    fake_client = _DaemonFakeClient()
    svc = ColabService(
        settings=settings,
        client=fake_client,  # type: ignore[arg-type]
        state=StateStore(settings.state_file, settings.state_lock_file),
        daemon_mode=False,
    )
    now = 2_000_000.0
    pings: list[str] = []
    refreshes: list[tuple[str, str, str, int]] = []
    monkeypatch.setattr(svc, "_probe_kernel_state", lambda _rt: "idle")
    monkeypatch.setattr(svc, "_ping_session_noop", lambda ses: pings.append(ses))
    monkeypatch.setattr(
        svc,
        "_background_drive_refresh",
        lambda slot, rt, ses, min_ttl: (
            refreshes.append((slot, rt, ses, min_ttl)) or {"token_expiry": "2026-12-22T12:00:00Z"}
        ),
    )

    svc.state.save(
        {
            "default_slot": "train",
            "slots": {
                "train": {
                    "runtime": "runtimes/r1",
                    "session": "runtimes/r1/sessions/s1",
                    "spec": "gpu_h100",
                    "created_at": now - 600,
                    "updated_at": now - 60,
                    "lifecycle": {
                        "keepalive": {
                            "minutes": 60,
                            "deadline_epoch": now + 1800,
                            "auto_delete_on_expire": True,
                            "pings": 0,
                            "last_ping_at": None,
                        },
                        "drive_auto_refresh": {
                            "every_minutes": 45,
                            "min_ttl_seconds": 2400,
                            "next_refresh_at": now - 1,
                            "refreshes": 0,
                        },
                        "job_watches": {
                            "j1": {"policy": "on_finish", "last_status": "running"},
                        },
                    },
                }
            },
        }
    )

    # Cross-session diagnostics visible straight from state.json.
    reg = svc.state.load()
    assert has_active_lifecycle_policies(reg) is True
    desc = describe_persisted_lifecycle(reg["slots"]["train"], now=now)
    assert desc["keepalive"]["remaining_minutes"] == 30.0
    assert desc["drive_auto_refresh"]["every_minutes"] == 45
    assert desc["auto_delete_policies"] == {"j1": "on_finish"}

    d = daemon.LifecycleDaemon(
        settings,
        service=svc,
        job_poll_interval_s=0.01,
        keepalive_interval_s=60.0,
        delete_retry_backoff_s=(0.0, 0.0),
    )

    # Job still running -> keeps alive, pings once, refreshes Drive once.
    monkeypatch.setattr(
        jobs, "get_job_status", lambda _c, _rt, _jid, tail_bytes=0: {"status": "running"}
    )
    active = d.run_once(now=now)
    assert active is True
    assert pings == ["runtimes/r1/sessions/s1"]
    assert refreshes == [("train", "runtimes/r1", "runtimes/r1/sessions/s1", 2400)]

    # Job finishes; delete fails all retries -> marks pending_delete instead of dropping.
    fake_client.fail_delete_count = 5
    monkeypatch.setattr(
        jobs, "get_job_status", lambda _c, _rt, _jid, tail_bytes=0: {"status": "succeeded"}
    )
    still_active = d.run_once(now=now + 5)
    assert still_active is True
    assert fake_client.deleted == []
    slot_after = svc.state.load()["slots"]["train"]
    assert slot_after["lifecycle"]["job_watches"]["j1"]["pending_delete"] is True
    assert "503" in slot_after["lifecycle"]["job_watches"]["j1"]["last_error"]

    # Next tick retries pending_delete and succeeds -> slot removed, daemon sees no policies.
    fake_client.fail_delete_count = 0
    remaining = d.run_once(now=now + 10)
    assert remaining is False
    assert fake_client.deleted == ["runtimes/r1"]
    assert svc.state.load()["slots"] == {}


def test_daemon_single_instance_lock_idle_exit_and_cli_status_stop(tmp_path: Path, capsys):
    settings = Settings.from_env(config_dir=tmp_path)
    fake_client = _DaemonFakeClient()
    svc = ColabService(
        settings=settings,
        client=fake_client,  # type: ignore[arg-type]
        state=StateStore(settings.state_file, settings.state_lock_file),
        daemon_mode=False,
    )

    # Empty state exits automatically after idle_exit_ticks.
    d1 = daemon.LifecycleDaemon(
        settings,
        service=svc,
        tick_seconds=0.02,
        idle_exit_ticks=2,
    )
    assert d1.serve_forever() == "idle_exit"

    # While d2 runs, a second daemon instance returns already_running immediately.
    d2 = daemon.LifecycleDaemon(
        settings,
        service=svc,
        tick_seconds=0.05,
        idle_exit_ticks=50,
    )
    results: list[str] = []
    t = threading.Thread(target=lambda: results.append(d2.serve_forever()))
    t.start()
    deadline = time.monotonic() + 2.0
    while not daemon.is_daemon_locked(settings) and time.monotonic() < deadline:
        time.sleep(0.01)
    assert daemon.is_daemon_locked(settings) is True

    d_dup = daemon.LifecycleDaemon(settings, service=svc, tick_seconds=0.02, idle_exit_ticks=1)
    assert d_dup.serve_forever() == "already_running"

    assert cli.main(["--config-dir", str(tmp_path), "daemon", "status"]) == 0
    assert json.loads(capsys.readouterr().out)["running"] is True

    assert cli.main(["--config-dir", str(tmp_path), "daemon", "stop"]) == 0
    stop_out = json.loads(capsys.readouterr().out)
    assert stop_out["ok"] is True
    assert stop_out["stopped"] is True
    t.join(timeout=3.0)
    assert results == ["stopped"]
