"""Tests for detached Colab job codegen, execution semantics, and non-blocking REST queries."""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from colab_headless_mcp import jobs, jupyter


class FakeClient:
    def get_connection_info(self, runtime_name: str) -> dict[str, str]:
        return {"url": "https://jupyter.invalid", "token": "tok"}


def test_validate_job_id_rejects_traversal_and_shell_chars():
    assert jobs.validate_job_id("train_run-01") == "train_run-01"
    for bad in ("", "../escape", "-dash", "a/b", "job;id", "space id"):
        with pytest.raises(ValueError, match="Invalid job_id"):
            jobs.validate_job_id(bad)


def test_generated_job_start_and_kill_code_parses_cleanly():
    start_code = jobs.build_job_start_code(
        "demo-job",
        "print('hello')",
        script_args=["--alpha", "1"],
    )
    ast.parse(start_code)
    kill_code = jobs.build_job_kill_code("demo-job", force=False)
    ast.parse(kill_code)


@pytest.mark.skipif(os.name != "posix", reason="Colab detached runner targets POSIX/Linux")
def test_generated_job_start_and_kill_code_runs_end_to_end_locally(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(jobs, "JOBS_ROOT", str(tmp_path / "colab-jobs"))
    start_code = jobs.build_job_start_code(
        "demo-job",
        "import sys; print('hello', sys.argv[1:])",
        script_args=["--alpha", "1"],
    )
    ast.parse(start_code)
    kill_code = jobs.build_job_kill_code("demo-job", force=False)
    ast.parse(kill_code)

    proc = subprocess.run(
        [sys.executable, "-c", start_code],
        check=True,
        capture_output=True,
        text=True,
        timeout=15,
    )
    initial = json.loads(proc.stdout.strip())
    assert initial["job_id"] == "demo-job"
    assert initial["pid"] > 0
    assert isinstance(initial.get("heartbeat_at"), float)

    meta_file = Path(initial["meta_path"])
    log_file = Path(initial["log_path"])
    deadline = time.time() + 10.0
    meta = initial
    while meta.get("status") == "running" and time.time() < deadline:
        time.sleep(0.05)
        meta = json.loads(meta_file.read_text(encoding="utf-8"))

    assert meta["status"] == "succeeded"
    assert meta["exit_code"] == 0
    assert "hello ['--alpha', '1']" in log_file.read_text(encoding="utf-8")


def test_get_job_status_logs_and_list_are_non_blocking_rest(monkeypatch):
    meta_bytes = json.dumps(
        {
            "job_id": "j1",
            "status": "running",
            "pid": 1234,
            "started_at": time.time() - 30.0,
        }
    ).encode()

    monkeypatch.setattr(
        jupyter, "read_remote_bytes", lambda client, rt, path, conn=None, timeout_s=30: meta_bytes
    )
    monkeypatch.setattr(
        jupyter,
        "tail_remote_file",
        lambda client, rt, path, tail_bytes=4096, conn=None, timeout_s=30: {
            "ok": True,
            "remote_path": path,
            "total_bytes": 12,
            "returned_bytes": 12,
            "truncated": False,
            "text": "epoch 1 ok\n",
        },
    )
    monkeypatch.setattr(
        jupyter,
        "list_remote_dir",
        lambda client, rt, path, timeout_s=30: {
            "ok": True,
            "entries": [{"name": "j1", "type": "directory"}],
        },
    )

    st = jobs.get_job_status(FakeClient(), "runtimes/r1", "j1")  # type: ignore[arg-type]
    assert st["ok"] is True
    assert st["status"] == "running"
    assert st["elapsed_s"] >= 29.0
    assert st["log_tail"] == "epoch 1 ok\n"

    logs = jobs.get_job_logs(FakeClient(), "runtimes/r1", "j1")  # type: ignore[arg-type]
    assert logs["job_id"] == "j1"
    assert logs["text"] == "epoch 1 ok\n"

    listed = jobs.list_jobs(FakeClient(), "runtimes/r1")  # type: ignore[arg-type]
    assert len(listed["jobs"]) == 1
    assert listed["jobs"][0]["job_id"] == "j1"
    assert "log_tail_lines" not in listed["jobs"][0]

    listed_with_tail = jobs.list_jobs(FakeClient(), "runtimes/r1", tail_lines=2)  # type: ignore[arg-type]
    assert listed_with_tail["jobs"][0]["log_tail_lines"] == ["epoch 1 ok"]
    assert listed_with_tail["jobs"][0]["log_bytes"] == 12

    # Incremental log reading with offset uses read_remote_range.
    monkeypatch.setattr(
        jupyter,
        "read_remote_range",
        lambda client, rt, path, offset=0, max_bytes=16384: {
            "ok": True,
            "remote_path": path,
            "offset": offset,
            "next_offset": offset + 5,
            "total_bytes": offset + 5,
            "returned_bytes": 5,
            "eof": True,
            "truncated": False,
            "text": "delta",
        },
    )
    inc = jobs.get_job_logs(FakeClient(), "runtimes/r1", "j1", offset=12)  # type: ignore[arg-type]
    assert inc["offset"] == 12
    assert inc["next_offset"] == 17
    assert inc["text"] == "delta"


def test_annotate_job_meta_flags_stale_heartbeat_as_stalled():
    now = 1_000_000.0
    healthy = jobs.annotate_job_meta(
        {
            "job_id": "ok",
            "status": "running",
            "started_at": now - 100.0,
            "heartbeat_at": now - 10.0,
        },
        now=now,
    )
    assert healthy["status"] == "running"
    assert healthy["heartbeat_age_s"] == 10.0
    assert "stale_warning" not in healthy

    stalled = jobs.annotate_job_meta(
        {
            "job_id": "oom",
            "status": "running",
            "started_at": now - 300.0,
            "heartbeat_at": now - 120.0,
        },
        now=now,
    )
    assert stalled["status"] == "stalled"
    assert stalled["heartbeat_age_s"] == 120.0
    assert "OOM" in stalled["stale_warning"]

    post_running = jobs.annotate_job_meta(
        {
            "job_id": "uploading",
            "status": "running_post",
            "started_at": now - 50.0,
            "heartbeat_at": now - 5.0,
        },
        now=now,
    )
    assert post_running["status"] == "running_post"
    assert post_running["elapsed_s"] == 50.0


@pytest.mark.skipif(os.name != "posix", reason="Colab detached runner targets POSIX/Linux")
def test_job_shell_command_telemetry_and_post_command_even_on_failure(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(jobs, "JOBS_ROOT", str(tmp_path / "colab-jobs"))
    marker = tmp_path / "post_ran.txt"
    start_code = jobs.build_job_start_code(
        "shell-hook",
        command="echo main-step && exit 3",
        post_command=f'echo "post_rc=$COLAB_JOB_EXIT_CODE id=$COLAB_JOB_ID" > "{marker}"',
    )
    ast.parse(start_code)

    proc = subprocess.run(
        [sys.executable, "-c", start_code],
        check=True,
        capture_output=True,
        text=True,
        timeout=15,
    )
    initial = json.loads(proc.stdout.strip())
    assert initial["mode"] == "shell"
    assert isinstance(initial.get("telemetry"), dict)
    assert initial["telemetry"]["tmp_free_gb"] > 0

    meta_file = Path(initial["meta_path"])
    deadline = time.time() + 10.0
    meta = initial
    while meta.get("status") in ("running", "running_post") and time.time() < deadline:
        time.sleep(0.05)
        meta = json.loads(meta_file.read_text(encoding="utf-8"))

    assert meta["status"] == "failed"
    assert meta["exit_code"] == 3
    assert meta["post_exit_code"] == 0
    assert marker.read_text(encoding="utf-8").strip() == "post_rc=3 id=shell-hook"
