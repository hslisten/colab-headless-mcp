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
            10,
            min_ttl_seconds=2400,
            probe_kernel_state=lambda _rt: "idle",
            refresh_fn=lambda *_a: {},
        )

    refreshed = threading.Event()
    calls: list[tuple[str, str, str, int]] = []

    def fake_refresh(slot: str, rt: str, ses: str, min_ttl: int):
        calls.append((slot, rt, ses, min_ttl))
        refreshed.set()
        return {"token_expiry": "2026-12-09T17:00:00Z", "ttl_seconds": 3600}

    res = mgr.set_drive_auto_refresh(
        "dl",
        "runtimes/r1",
        "runtimes/r1/sessions/s1",
        45,
        min_ttl_seconds=2400,
        probe_kernel_state=lambda _rt: "idle",
        refresh_fn=fake_refresh,
        interval_s=0.02,
    )
    assert res["enabled"] is True
    assert refreshed.wait(timeout=2.0) is True
    assert calls[0] == ("dl", "runtimes/r1", "runtimes/r1/sessions/s1", 2400)
    desc = mgr.describe_slot("dl")
    assert desc["drive_auto_refresh"]["refreshes"] >= 1
    assert desc["drive_auto_refresh"]["last_token_expiry"] == "2026-12-09T17:00:00Z"

    # Passing 0 disables cleanly.
    off = mgr.set_drive_auto_refresh(
        "dl",
        "runtimes/r1",
        "runtimes/r1/sessions/s1",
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
    assert mgr.describe_slot("gpu")["auto_delete_policies"] == {"train-1": "on_finish"}
    assert deleted.wait(timeout=2.0) is True
    assert deleted_targets == [("gpu", "runtimes/h100-1")]
    mgr.close()


def test_job_exit_watcher_policies_preserve_vm_on_manual_kill_and_support_slot_rename():
    mgr = SlotLifecycleManager()
    deleted_targets: list[tuple[str, str]] = []
    deleted = threading.Event()

    def delete_fn(slot: str, rt: str) -> None:
        deleted_targets.append((slot, rt))
        deleted.set()

    # Default policy "on_finish" must NOT delete the VM when a job is manually killed.
    mgr.watch_job_exit_delete(
        "a100",
        "runtimes/a100-1",
        "j-killed",
        policy="on_finish",
        poll_status_fn=lambda _rt, _jid: {"status": "killed"},
        delete_fn=delete_fn,
        poll_interval_s=0.01,
    )
    time.sleep(0.08)
    assert deleted.is_set() is False
    assert deleted_targets == []
    assert mgr.describe_slot("a100") == {}

    # Policy "on_success" must NOT delete the VM on failed status.
    mgr.watch_job_exit_delete(
        "a100",
        "runtimes/a100-1",
        "j-failed",
        policy="on_success",
        poll_status_fn=lambda _rt, _jid: {"status": "failed"},
        delete_fn=delete_fn,
        poll_interval_s=0.01,
    )
    time.sleep(0.08)
    assert deleted.is_set() is False

    # cancel_job_watch + rename_slot/swap migrate controllers cleanly.
    mgr.set_keepalive(
        "slot-a",
        "runtimes/r-a",
        "s-a",
        10,
        probe_kernel_state=lambda _rt: "idle",
        ping_fn=lambda _s: None,
        delete_fn=delete_fn,
        interval_s=10.0,
    )
    mgr.watch_job_exit_delete(
        "slot-a",
        "runtimes/r-a",
        "j-run",
        policy="always",
        poll_status_fn=lambda _rt, _jid: {"status": "running"},
        delete_fn=delete_fn,
        poll_interval_s=10.0,
    )
    mgr.rename_slot("slot-a", "slot-b", swap=False)
    assert mgr.describe_slot("slot-a") == {}
    assert mgr.describe_slot("slot-b")["auto_delete_policies"] == {"j-run": "always"}
    mgr.update_session("slot-b", "s-b-new")
    assert mgr._keepalives["slot-b"].session == "s-b-new"
    assert mgr.cancel_job_watch(runtime="runtimes/r-a", job_id="j-run") == ["j-run"]
    assert "auto_delete_on_jobs" not in mgr.describe_slot("slot-b")
    mgr.close()


def test_delete_with_retries_retries_and_reports_redacted_errors():
    from colab_headless_mcp.lifecycle import delete_with_retries

    attempts = 0
    seen_errors: list[tuple[int, str]] = []

    def flaky_del(_slot: str, _rt: str):
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise RuntimeError("HTTP 503 with ya29.super_secret_token_123456")
        return {"ok": True}

    ok = delete_with_retries(
        flaky_del,
        "gpu",
        "runtimes/r1",
        max_attempts=4,
        backoff_s=(0.0, 0.0, 0.0),
        on_error=lambda idx, err: seen_errors.append((idx, err)),
    )
    assert ok is True
    assert attempts == 3
    assert len(seen_errors) == 2
    assert "ya29.super_secret_token_123456" not in seen_errors[0][1]

    always_fail_errors: list[str] = []
    failed = delete_with_retries(
        lambda _s, _r: {"ok": False, "detail": "upstream 502"},
        "gpu",
        "runtimes/r1",
        max_attempts=2,
        backoff_s=(0.0,),
        on_error=lambda _idx, err: always_fail_errors.append(err),
    )
    assert failed is False
    assert len(always_fail_errors) == 2
