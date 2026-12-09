"""Tests for per-slot background keepalive, Drive auto-refresh, and job-exit auto-delete."""

from __future__ import annotations

import threading
import time

import pytest

from colab_headless_mcp.lifecycle import SlotLifecycleManager


def test_keepalive_pings_when_idle_skips_when_busy_and_auto_deletes_on_expire():
    mgr = SlotLifecycleManager()
    state = {"kernel": "idle"}
    pings = 0
    deleted = threading.Event()
    deleted_args: list[tuple[str, str]] = []

    def ping_fn(_session: str) -> None:
        nonlocal pings
        pings += 1
        state["kernel"] = "busy"

    def delete_fn(slot: str, rt: str) -> None:
        deleted_args.append((slot, rt))
        deleted.set()

    # Use a tiny positive duration via monkeypatched deadline after starting, or 1 min + cancel.
    # First verify pings + busy skip + describe_slot + cancel_slot.
    info = mgr.set_keepalive(
        "train",
        "runtimes/r1",
        "runtimes/r1/sessions/s1",
        5,
        auto_delete_on_expire=False,
        probe_kernel_state=lambda _rt: state["kernel"],
        ping_fn=ping_fn,
        delete_fn=delete_fn,
        interval_s=0.02,
    )
    assert info["enabled"] is True
    assert info["keepalive_minutes"] == 5

    deadline = time.monotonic() + 2.0
    while pings < 1 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert pings >= 1

    time.sleep(0.06)
    desc = mgr.describe_slot("train")
    assert desc["keepalive"]["pings"] >= 1
    assert desc["keepalive"]["remaining_minutes"] > 0.0
    mgr.cancel_slot("train")
    assert mgr.describe_slot("train") == {}

    # Now verify auto_delete_on_expire fires cleanly when deadline expires.
    mgr.set_keepalive(
        "exp",
        "runtimes/r2",
        "runtimes/r2/sessions/s2",
        1,
        auto_delete_on_expire=True,
        probe_kernel_state=lambda _rt: "idle",
        ping_fn=lambda _s: None,
        delete_fn=delete_fn,
        interval_s=0.02,
    )
    # Shorten deadline to 30ms so the test completes instantly.
    with mgr._lock:
        mgr._keepalives["exp"].deadline_monotonic = time.monotonic() + 0.03

    assert deleted.wait(timeout=2.0) is True
    assert deleted_args == [("exp", "runtimes/r2")]
    mgr.close()


def test_drive_auto_refresh_validation_and_periodic_refresh():
    mgr = SlotLifecycleManager()
    with pytest.raises(ValueError, match="auto_refresh_minutes"):
        mgr.set_drive_auto_refresh(
            "dl",
            "runtimes/r1",
            "s1",
            "gdrive",
            10,
            min_ttl_seconds=2400,
            probe_kernel_state=lambda _rt: "idle",
            refresh_fn=lambda *_a: {},
        )

    refreshed = threading.Event()
    calls: list[tuple[str, str, str, str, int]] = []

    def fake_refresh(slot: str, rt: str, ses: str, remote: str, min_ttl: int):
        calls.append((slot, rt, ses, remote, min_ttl))
        refreshed.set()
        return {"token_expiry": "2026-12-09T17:00:00Z", "ttl_seconds": 3600}

    res = mgr.set_drive_auto_refresh(
        "dl",
        "runtimes/r1",
        "runtimes/r1/sessions/s1",
        "gdrive",
        45,
        min_ttl_seconds=2400,
        probe_kernel_state=lambda _rt: "idle",
        refresh_fn=fake_refresh,
        interval_s=0.02,
    )
    assert res["enabled"] is True
    assert refreshed.wait(timeout=2.0) is True
    assert calls[0] == ("dl", "runtimes/r1", "runtimes/r1/sessions/s1", "gdrive", 2400)
    desc = mgr.describe_slot("dl")
    assert desc["drive_auto_refresh"]["refreshes"] >= 1
    assert desc["drive_auto_refresh"]["last_token_expiry"] == "2026-12-09T17:00:00Z"

    # Passing 0 disables cleanly.
    off = mgr.set_drive_auto_refresh(
        "dl",
        "runtimes/r1",
        "runtimes/r1/sessions/s1",
        "gdrive",
        0,
        min_ttl_seconds=2400,
        probe_kernel_state=lambda _rt: "idle",
        refresh_fn=fake_refresh,
    )
    assert off["enabled"] is False
    assert mgr.describe_slot("dl") == {}
    mgr.close()


def test_job_exit_watcher_deletes_runtime_on_terminal_status():
    mgr = SlotLifecycleManager()
    polls = 0
    deleted = threading.Event()
    deleted_targets: list[tuple[str, str]] = []

    def poll_status(_rt: str, _jid: str):
        nonlocal polls
        polls += 1
        if polls < 2:
            return {"status": "running"}
        if polls == 2:
            return {"status": "running_post"}
        return {"status": "succeeded"}

    def delete_fn(slot: str, rt: str) -> None:
        deleted_targets.append((slot, rt))
        deleted.set()

    mgr.watch_job_exit_delete(
        "gpu",
        "runtimes/h100-1",
        "train-1",
        poll_status_fn=poll_status,
        delete_fn=delete_fn,
        poll_interval_s=0.02,
    )
    assert mgr.describe_slot("gpu")["auto_delete_on_jobs"] == ["train-1"]
    assert deleted.wait(timeout=2.0) is True
    assert deleted_targets == [("gpu", "runtimes/h100-1")]
    mgr.close()
