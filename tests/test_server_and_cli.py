"""End-to-end tests for ColabService, stdio JSON-RPC 2.0 MCP server, and CLI."""

from __future__ import annotations

import http.client
import io
import json
import re
import threading
from pathlib import Path
from typing import Any

import pytest

from colab_headless_mcp import cli, jobs, jupyter, tools
from colab_headless_mcp.config import (
    INSTRUCTIONS_MAX_CHARS,
    SPECS,
    RequestCancelledError,
    Settings,
    bind_call_context,
)
from colab_headless_mcp.server import McpStdioServer
from colab_headless_mcp.state import StateStore
from colab_headless_mcp.tools import ColabService


class MockUpstreamClient:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.timeout_first_exec = False
        self.incomplete_read_first_exec = False
        self.http_502_first_exec = False
        self.error_timeout_first_exec = False
        self.exec_attempts = 0
        self.runtime_counter = 0
        self.fail_next_exec_with_secret: str | None = None
        self.fail_specs: set[str] = set()
        self.eligible_specs: list[dict[str, Any]] = [
            {
                "eligible": True,
                "runtimeSpec": {
                    "accelerator": "L4",
                    "shape": "SHAPE_STANDARD",
                    "variant": "VARIANT_GPU",
                },
            }
        ]
        self.active_runtimes_payload: dict[str, Any] = {"runtimes": []}

    def get_connection_info(self, runtime_name: str) -> dict[str, str]:
        return {"url": "https://jupyter.invalid", "token": "mock_proxy_token"}

    def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        timeout_s: int = 660,
    ) -> dict[str, Any]:
        args = dict(arguments or {})
        self.calls.append((name, args))
        if name == "get_subscription":
            return {"text": "PRO_PLUS", "structured": {"tier": "PRO_PLUS"}, "is_error": False}
        if name == "list_runtime_specs":
            return {
                "text": "",
                "structured": {"runtimeSpecs": self.eligible_specs},
                "is_error": False,
            }
        if name == "list_runtimes":
            return {"text": "", "structured": self.active_runtimes_payload, "is_error": False}
        if name == "get_runtime":
            return {"text": "", "structured": {"name": args["name"]}, "is_error": False}
        if name == "create_runtime":
            req_spec = (args.get("runtime") or {}).get("runtimeSpec") or {}
            acc = str(req_spec.get("accelerator", "")).upper()
            shape = str(req_spec.get("shape", "")).upper()
            for spec_key, spec_val in SPECS.items():
                if (
                    spec_val["accelerator"] == acc
                    and spec_val["shape"] == shape
                    and spec_key in self.fail_specs
                ):
                    return {
                        "text": "Precondition check failed.",
                        "structured": None,
                        "is_error": True,
                    }
            self.runtime_counter += 1
            rt_name = (
                "runtimes/rt-demo"
                if self.runtime_counter == 1
                else f"runtimes/rt-demo-{self.runtime_counter}"
            )
            return {"text": "", "structured": {"name": rt_name}, "is_error": False}
        if name == "create_session":
            return {
                "text": "",
                "structured": {"name": f"{args['parent']}/sessions/s-demo"},
                "is_error": False,
            }
        if name == "execute_code":
            self.exec_attempts += 1
            if self.timeout_first_exec and self.exec_attempts == 1:
                raise TimeoutError("Read timed out after 240s")
            if self.incomplete_read_first_exec and self.exec_attempts == 1:
                raise http.client.IncompleteRead(b"partial", 500)
            if self.http_502_first_exec and self.exec_attempts == 1:
                raise RuntimeError("Colab MCP HTTP 502: Bad Gateway")
            if self.error_timeout_first_exec and self.exec_attempts == 1:
                return {
                    "text": "DEADLINE_EXCEEDED: execution stream timed out",
                    "structured": None,
                    "is_error": True,
                }
            if self.fail_next_exec_with_secret is not None:
                leak = self.fail_next_exec_with_secret
                self.fail_next_exec_with_secret = None
                return {
                    "text": "",
                    "structured": {"stderr": f"boom with {leak}", "executionError": "Error"},
                    "is_error": True,
                }
            return {
                "text": "",
                "structured": {"stdout": "hello from colab\n", "stderr": ""},
                "is_error": False,
            }
        if name == "delete_runtime":
            return {"text": "deleted", "structured": None, "is_error": False}
        raise AssertionError(f"Unexpected upstream tool {name}")


def _make_service(tmp_path: Path) -> tuple[ColabService, MockUpstreamClient]:
    settings = Settings.from_env(config_dir=tmp_path)
    client = MockUpstreamClient()
    service = ColabService(
        settings=settings,
        client=client,  # type: ignore[arg-type]
        state=StateStore(settings.state_file, settings.state_lock_file),
    )
    return service, client


def test_stdio_mcp_protocol_lifecycle_and_tool_schemas(tmp_path: Path):
    service, _ = _make_service(tmp_path)
    requests = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "ping"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "status"}},
        {"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": "colab_status"}},
        {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "nonexistent"}},
        {"jsonrpc": "2.0", "id": 6, "method": "unknown/method"},
    ]
    stdin_buf = io.StringIO("\n".join(json.dumps(r) for r in requests) + "\n{bad json\n")
    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()

    McpStdioServer(service, stdin=stdin_buf, stdout=stdout_buf, stderr=stderr_buf).serve_forever()
    responses = [json.loads(line) for line in stdout_buf.getvalue().splitlines() if line.strip()]

    assert responses[0]["id"] == 1
    assert responses[0]["result"]["serverInfo"]["name"] == "colab-headless-mcp"
    assert responses[1] == {"jsonrpc": "2.0", "id": 2, "result": {}}

    tools = {t["name"]: t for t in responses[2]["result"]["tools"]}
    assert set(tools) == {
        "status",
        "ensure_runtime",
        "exec",
        "job",
        "inspect",
        "upload",
        "download",
        "connect_drive",
        "inject_secret",
        "list",
        "delete",
    }
    # Ensure schema descriptions stay synchronized with SPECS (no phantom gpu_l4_highmem).
    ensure_desc = tools["ensure_runtime"]["description"]
    assert "gpu_l4_highmem" not in ensure_desc
    for spec_name in SPECS:
        assert spec_name in ensure_desc
    assert "path" in tools["exec"]["inputSchema"]["properties"]
    assert "command" in tools["exec"]["inputSchema"]["properties"]
    assert "wait_timeout_seconds" in tools["ensure_runtime"]["inputSchema"]["properties"]
    assert "keepalive_minutes" in tools["ensure_runtime"]["inputSchema"]["properties"]
    assert "rename_to" in tools["ensure_runtime"]["inputSchema"]["properties"]
    assert "delete_runtime_on" in tools["job"]["inputSchema"]["properties"]
    assert "keep_runtime" in tools["job"]["inputSchema"]["properties"]
    assert "tail_lines" in tools["job"]["inputSchema"]["properties"]
    assert "auto_refresh_minutes" in tools["connect_drive"]["inputSchema"]["properties"]
    assert "remote" not in tools["connect_drive"]["inputSchema"]["properties"]

    by_id = {r["id"]: r for r in responses if r.get("id") is not None}
    assert by_id[4]["result"]["structuredContent"]["subscription"] == {"tier": "PRO_PLUS"}
    # Legacy colab_* alias continues to dispatch transparently.
    assert by_id[7]["result"]["structuredContent"]["subscription"] == {"tier": "PRO_PLUS"}
    assert by_id[5]["result"]["isError"] is True
    assert by_id[6]["error"]["code"] == -32601
    parse_errors = [r for r in responses if r.get("id") is None]
    assert len(parse_errors) == 1
    assert parse_errors[0]["error"]["code"] == -32700


def test_exec_continuation_and_ephemeral_keep_false(tmp_path: Path):
    service, client = _make_service(tmp_path)
    client.timeout_first_exec = True

    out = service.handle_exec({"code": "print(1)", "spec": "auto", "keep": False, "slot": "job1"})
    assert out["ok"] is True
    assert out["continuations"] == 1
    assert out["spec"] == "gpu_l4"
    assert out["kept"] is False

    exec_calls = [args for name, args in client.calls if name == "execute_code"]
    assert len(exec_calls) == 2
    assert exec_calls[0]["executionId"] == exec_calls[1]["executionId"]
    assert any(name == "delete_runtime" for name, _ in client.calls)
    assert service.state.load()["slots"] == {}


def test_run_script_cleans_up_temp_file_and_redacts_secret_errors(tmp_path: Path, monkeypatch):
    service, client = _make_service(tmp_path)
    script = tmp_path / "demo.py"
    script.write_text("print('hi')\n", encoding="utf-8")

    res = service.handle_exec({"path": str(script), "args": ["--flag"], "spec": "cpu"})
    assert res["ok"] is True
    exec_code = [args["code"] for name, args in client.calls if name == "execute_code"][-1]
    assert "os.unlink(_path)" in exec_code
    assert "'--flag'" in exec_code

    # Shell command mode on colab_exec also wraps cleanly.
    cmd_res = service.handle_exec({"command": "echo hi && ls", "workdir": "/tmp", "spec": "cpu"})
    assert cmd_res["ok"] is True
    cmd_code = [args["code"] for name, args in client.calls if name == "execute_code"][-1]
    assert "echo hi && ls" in cmd_code
    assert "'/tmp'" in cmd_code

    # Verify secret redaction when remote drive/secret injection errors out.
    monkeypatch.setenv("COLAB_MCP_ALLOWED_ENV", "MY_TOKEN")
    monkeypatch.setenv("MY_TOKEN", "very_sensitive_secret_777")
    client.fail_next_exec_with_secret = "very_sensitive_secret_777"
    with io.StringIO() as out_buf:
        server = McpStdioServer(service, stdout=out_buf)
        resp = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 9,
                "method": "tools/call",
                "params": {"name": "inject_secret", "arguments": {"name": "MY_TOKEN"}},
            }
        )
        assert resp is not None
        assert resp["result"]["isError"] is True
        assert "very_sensitive_secret_777" not in resp["result"]["content"][0]["text"]


def test_cli_dispatches_status_ensure_and_delete(tmp_path: Path, capsys):
    service, _ = _make_service(tmp_path)
    assert cli.main(["status"], service=service) == 0
    assert json.loads(capsys.readouterr().out)["subscription"] == {"tier": "PRO_PLUS"}

    assert cli.main(["ensure", "--slot", "w1", "--spec", "cpu"], service=service) == 0
    ensured = json.loads(capsys.readouterr().out)
    assert ensured["slot"] == "w1"
    assert ensured["spec"] == "cpu"

    assert cli.main(["delete", "--slot", "w1"], service=service) == 0
    deleted = json.loads(capsys.readouterr().out)
    assert deleted["ok"] is True
    assert deleted["removed_slots"] == ["w1"]


def test_slot_spec_mismatch_refuses_to_orphan_running_vm(tmp_path: Path):
    service, _ = _make_service(tmp_path)
    ensured = service.handle_ensure_runtime({"slot": "work", "spec": "gpu_l4"})
    assert ensured["spec"] == "gpu_l4"

    # Reusing with spec='auto' or matching spec succeeds.
    reused = service.handle_ensure_runtime({"slot": "work", "spec": "auto"})
    assert reused["reused_runtime"] is True

    # Requesting a conflicting spec on the same active slot must raise instead of leaking the VM.
    with pytest.raises(ValueError, match="already holds active runtime"):
        service.handle_ensure_runtime({"slot": "work", "spec": "cpu"})


def test_exec_continues_when_upstream_returns_mcp_deadline_error(tmp_path: Path):
    service, client = _make_service(tmp_path)
    client.error_timeout_first_exec = True

    out = service.handle_exec({"code": "print(1)", "spec": "cpu", "slot": "longjob"})
    assert out["ok"] is True
    assert out["continuations"] == 1
    exec_calls = [args for name, args in client.calls if name == "execute_code"]
    assert len(exec_calls) == 2
    assert exec_calls[0]["executionId"] == exec_calls[1]["executionId"]


def test_exec_continues_on_incomplete_read_and_http_502(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("colab_headless_mcp.tools.time.sleep", lambda _s: None)
    service, client = _make_service(tmp_path)
    client.incomplete_read_first_exec = True
    out = service.handle_exec({"code": "print(1)", "spec": "cpu", "slot": "inc"})
    assert out["ok"] is True
    assert out["continuations"] == 1

    service2, client2 = _make_service(tmp_path / "sub2")
    client2.http_502_first_exec = True
    out2 = service2.handle_exec({"code": "print(2)", "spec": "cpu", "slot": "b502"})
    assert out2["ok"] is True
    assert out2["continuations"] == 1


def test_ensure_runtime_auto_falls_back_on_precondition_failure(tmp_path: Path):
    service, client = _make_service(tmp_path)
    client.eligible_specs = [
        {"eligible": True, "runtimeSpec": SPECS["gpu_h100"]},
        {"eligible": True, "runtimeSpec": SPECS["gpu_a100_highmem"]},
        {"eligible": True, "runtimeSpec": SPECS["gpu_l4"]},
    ]
    client.fail_specs = {"gpu_h100", "gpu_a100_highmem"}

    ensured = service.handle_ensure_runtime({"spec": "gpu_best", "slot": "train"})
    assert ensured["spec"] == "gpu_l4"
    assert [a["spec"] for a in ensured["fallback_attempts"]] == ["gpu_h100", "gpu_a100_highmem"]

    # Comma-separated explicit fallback list also steps down cleanly.
    service2, client2 = _make_service(tmp_path / "sub")
    client2.fail_specs = {"gpu_h100"}
    ensured2 = service2.handle_ensure_runtime({"spec": "gpu_h100,gpu_l4", "slot": "train2"})
    assert ensured2["spec"] == "gpu_l4"
    assert len(ensured2["fallback_attempts"]) == 1


def test_status_and_list_redact_runtime_jwt_and_enrich_slots(tmp_path: Path, monkeypatch):
    service, client = _make_service(tmp_path)
    secret_jwt = "eyJhbGciOiJFUzI1NiJ9.eyJhdWQiOiJncHUtbDQifQ.SignatureSecretXYZ"
    ensured = service.handle_ensure_runtime({"slot": "g1", "spec": "gpu_l4"})
    client.active_runtimes_payload = {
        "runtimes": [
            {
                "name": ensured["runtime"],
                "connectionInfo": {
                    "url": "https://rt-demo.colab.dev",
                    "token": secret_jwt,
                    "expireTime": "2026-12-07T12:00:00Z",
                },
            }
        ]
    }
    monkeypatch.setattr(
        jupyter,
        "list_kernels",
        lambda _c, _rt, timeout_s=5: [{"id": "k1", "name": "python3", "execution_state": "idle"}],
    )

    st = service.handle_status({})
    assert st["active_runtimes"]["runtimes"][0]["connectionInfo"]["token"] == "[REDACTED]"
    assert secret_jwt not in json.dumps(st)
    assert st["managed_state"]["slots"]["g1"]["kernel_state"] == "idle"
    assert st["managed_state"]["slots"]["g1"]["stale"] is False
    assert "uptime_minutes" in st["managed_state"]["slots"]["g1"]

    ls = service.handle_list({})
    assert ls["active_runtimes"]["runtimes"][0]["connectionInfo"]["token"] == "[REDACTED]"
    assert ls["managed_state"]["slots"]["g1"]["kernel_state"] == "idle"

    # Reclaimed runtime disappears from active_runtimes -> flagged stale and pruned on request.
    client.active_runtimes_payload = {"runtimes": []}
    stale_ls = service.handle_list({})
    assert stale_ls["managed_state"]["slots"]["g1"]["stale"] is True
    assert stale_ls["managed_state"]["slots"]["g1"]["kernel_state"] == "terminated"

    pruned = service.handle_list({"prune_stale": True})
    assert pruned["pruned_slots"] == ["g1"]
    assert pruned["managed_state"]["slots"] == {}


def test_inspect_job_and_busy_drive_fast_fail(tmp_path: Path, monkeypatch, capsys):
    service, _ = _make_service(tmp_path)
    service.handle_ensure_runtime({"slot": "s1", "spec": "cpu"})

    monkeypatch.setattr(
        jupyter,
        "list_kernels",
        lambda _c, _rt, timeout_s=15: [{"id": "k1", "name": "python3", "execution_state": "busy"}],
    )
    ins = service.handle_inspect({"action": "kernel", "slot": "s1"})
    assert ins["kernels"][0]["execution_state"] == "busy"

    # Connect drive must fail fast instead of hanging when the main kernel is busy.
    from colab_headless_mcp import drive

    monkeypatch.setattr(
        drive,
        "mint_ephemeral_drive_token",
        lambda token_file, **_kw: drive.EphemeralDriveToken(
            access_token="t",
            expiry="2026-12-12T13:00:00Z",
            ttl_seconds=3600,
            refreshed=True,
        ),
    )
    with pytest.raises(RuntimeError, match="currently busy"):
        service.handle_connect_drive({"slot": "s1"})

    # Switch mock kernel to idle and verify colab_job + CLI inspect/job dispatch.
    monkeypatch.setattr(
        jupyter,
        "list_kernels",
        lambda _c, _rt, timeout_s=15: [{"id": "k1", "name": "python3", "execution_state": "idle"}],
    )
    monkeypatch.setattr(
        jobs,
        "get_job_status",
        lambda _c, _rt, jid, tail_bytes=4096: {"ok": True, "job_id": jid, "status": "running"},
    )
    assert cli.main(["inspect", "kernel", "--slot", "s1"], service=service) == 0
    assert json.loads(capsys.readouterr().out)["action"] == "kernel"
    assert cli.main(["job", "status", "--slot", "s1", "--job-id", "j42"], service=service) == 0
    assert json.loads(capsys.readouterr().out)["job_id"] == "j42"


def test_job_kill_targets_explicit_runtime_without_spawning_new_vm(tmp_path: Path, monkeypatch):
    service, client = _make_service(tmp_path)
    first = service.handle_ensure_runtime({"slot": "s1", "spec": "cpu"})
    second = service.handle_ensure_runtime({"slot": "s2", "spec": "gpu_l4"})
    create_count_before = sum(1 for name, _ in client.calls if name == "create_runtime")

    monkeypatch.setattr(
        jupyter,
        "list_kernels",
        lambda _c, _rt, timeout_s=5: [{"id": "k1", "name": "python3", "execution_state": "idle"}],
    )

    killed = service.handle_job({"action": "kill", "runtime": second["runtime"], "job_id": "j9"})
    assert killed["ok"] is True
    assert killed["runtime"] == second["runtime"]
    assert killed["runtime"] != first["runtime"]
    assert sum(1 for name, _ in client.calls if name == "create_runtime") == create_count_before
    exec_calls = [args for name, args in client.calls if name == "execute_code"]
    assert exec_calls[-1]["session"] == second["session"]

    # Busy kernel must fast-fail kill with interrupt guidance.
    monkeypatch.setattr(
        jupyter,
        "list_kernels",
        lambda _c, _rt, timeout_s=5: [{"id": "k1", "name": "python3", "execution_state": "busy"}],
    )
    with pytest.raises(RuntimeError, match="interrupt"):
        service.handle_job({"action": "kill", "runtime": second["runtime"], "job_id": "j9"})


def test_mcp_stdio_server_dispatches_tool_calls_concurrently(tmp_path: Path):
    import threading
    import time

    service, _ = _make_service(tmp_path)
    barrier = threading.Barrier(2, timeout=3.0)

    def slow_tool(_args: dict[str, Any]) -> dict[str, Any]:
        # Both concurrent calls MUST reach the barrier together; sequential dispatch would deadlock.
        barrier.wait()
        return {"ok": True, "ts": time.monotonic()}

    req_lines = [
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": "c1",
                "method": "tools/call",
                "params": {"name": "list", "arguments": {}},
            }
        ),
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": "c2",
                "method": "tools/call",
                "params": {"name": "list", "arguments": {}},
            }
        ),
    ]
    out_stream = io.StringIO()
    err_stream = io.StringIO()
    server = McpStdioServer(
        service=service,
        stdin=io.StringIO("\n".join(req_lines) + "\n"),
        stdout=out_stream,
        stderr=err_stream,
        max_workers=4,
    )
    server._tools["list"]["handler"] = slow_tool
    server.serve_forever()

    responses = [json.loads(line) for line in out_stream.getvalue().splitlines() if line.strip()]
    assert {r["id"] for r in responses} == {"c1", "c2"}
    assert all(r["result"]["structuredContent"]["ok"] is True for r in responses)


def test_cli_inspect_interrupt_restart_and_offset_logs(tmp_path: Path, monkeypatch, capsys):
    service, _ = _make_service(tmp_path)
    service.handle_ensure_runtime({"slot": "g1", "spec": "cpu"})

    monkeypatch.setattr(
        jupyter,
        "interrupt_kernel",
        lambda _c, rt, kernel_id=None: {
            "ok": True,
            "runtime": rt,
            "action": "interrupt",
            "kernel_id": kernel_id or "k1",
        },
    )
    monkeypatch.setattr(
        jupyter,
        "restart_kernel",
        lambda _c, rt, kernel_id=None: {
            "ok": True,
            "runtime": rt,
            "action": "restart",
            "kernel_id": kernel_id or "k1",
        },
    )
    monkeypatch.setattr(
        jupyter,
        "read_remote_range",
        lambda _c, _rt, path, offset=0, max_bytes=8192: {
            "ok": True,
            "remote_path": path,
            "offset": offset,
            "next_offset": offset + 4,
            "total_bytes": offset + 4,
            "returned_bytes": 4,
            "eof": True,
            "truncated": False,
            "text": "next",
        },
    )

    assert cli.main(["inspect", "interrupt", "--slot", "g1"], service=service) == 0
    assert json.loads(capsys.readouterr().out)["action"] == "interrupt"

    assert (
        cli.main(["inspect", "restart", "--slot", "g1", "--kernel-id", "k9"], service=service) == 0
    )
    out_restart = json.loads(capsys.readouterr().out)
    assert out_restart["action"] == "restart"
    assert out_restart["kernel_id"] == "k9"

    assert (
        cli.main(
            ["inspect", "tail", "--slot", "g1", "--remote", "/tmp/a.log", "--offset", "10"],
            service=service,
        )
        == 0
    )
    out_tail = json.loads(capsys.readouterr().out)
    assert out_tail["offset"] == 10
    assert out_tail["next_offset"] == 14

    assert (
        cli.main(
            ["job", "logs", "--slot", "g1", "--job-id", "j1", "--offset", "20"],
            service=service,
        )
        == 0
    )
    out_logs = json.loads(capsys.readouterr().out)
    assert out_logs["offset"] == 20
    assert out_logs["next_offset"] == 24


def test_connect_drive_exposes_ttl_metadata_and_fast_verify_quota_false(
    tmp_path: Path, monkeypatch, capsys
):
    from colab_headless_mcp import drive

    service, client = _make_service(tmp_path)
    service.handle_ensure_runtime({"slot": "dl", "spec": "cpu"})
    monkeypatch.setattr(
        jupyter,
        "list_kernels",
        lambda _c, _rt, timeout_s=5: [{"id": "k1", "name": "python3", "execution_state": "idle"}],
    )

    seen_kwargs: list[dict[str, Any]] = []

    def fake_mint(token_file, **kw):
        seen_kwargs.append(dict(kw))
        return drive.EphemeralDriveToken(
            access_token="tok_fresh",
            expiry="2026-12-12T20:00:00Z",
            ttl_seconds=3590,
            refreshed=True,
        )

    monkeypatch.setattr(drive, "mint_ephemeral_drive_token", fake_mint)
    assert (
        cli.main(
            [
                "connect-drive",
                "--slot",
                "dl",
                "--min-ttl",
                "3000",
                "--force-refresh",
                "--no-verify-quota",
            ],
            service=service,
        )
        == 0
    )
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True
    assert out["token_path"] == drive.EPHEMERAL_SHM_DRIVE_TOKEN
    assert out["client_module"] == "colab_drive"
    assert out["token_expiry"] == "2026-12-12T20:00:00Z"
    assert out["ttl_seconds"] == 3590
    assert out["token_refreshed"] is True
    assert out["verified_remote_quota"] is False
    assert seen_kwargs == [{"min_ttl_seconds": 3000, "force_refresh": True}]
    exec_code = [args["code"] for name, args in client.calls if name == "execute_code"][-1]
    assert "_colab_drive.about()" not in exec_code
    assert "_deploy_colab_drive" in exec_code


def test_per_slot_lock_prevents_duplicate_vm_creation_on_concurrent_ensure(tmp_path: Path):
    import threading
    import time

    service, client = _make_service(tmp_path)
    orig_call_tool = client.call_tool

    def slow_create(name: str, arguments=None, *, timeout_s=660):
        if name == "create_runtime":
            time.sleep(0.08)
        return orig_call_tool(name, arguments, timeout_s=timeout_s)

    client.call_tool = slow_create  # type: ignore[method-assign]

    results: list[dict[str, Any]] = []
    errors: list[Exception] = []

    def worker() -> None:
        try:
            results.append(service.handle_ensure_runtime({"slot": "shared", "spec": "cpu"}))
        except Exception as exc:
            errors.append(exc)

    t1 = threading.Thread(target=worker)
    t2 = threading.Thread(target=worker)
    t1.start()
    t2.start()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)

    assert not errors
    assert len(results) == 2
    assert results[0]["runtime"] == results[1]["runtime"]
    assert sum(1 for name, _ in client.calls if name == "create_runtime") == 1
    assert sorted(r["reused_runtime"] for r in results) == [False, True]
    service.close()


def test_ensure_runtime_wait_poll_and_keepalive_and_all_slots_job_list(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("colab_headless_mcp.tools.time.sleep", lambda _s: None)
    service, client = _make_service(tmp_path)
    orig_call = client.call_tool
    create_tries = 0

    def flaky_capacity(name: str, arguments=None, *, timeout_s=660):
        nonlocal create_tries
        if name == "create_runtime":
            create_tries += 1
            if create_tries <= 2:
                return {
                    "text": "RESOURCE_EXHAUSTED: no capacity",
                    "structured": None,
                    "is_error": True,
                }
        return orig_call(name, arguments, timeout_s=timeout_s)

    client.call_tool = flaky_capacity  # type: ignore[method-assign]
    ensured = service.handle_ensure_runtime(
        {
            "slot": "gpu",
            "spec": "gpu_h100,gpu_a100_highmem",
            "wait_timeout_seconds": 30,
            "retry_interval_seconds": 1,
            "keepalive_minutes": 30,
            "auto_delete_on_expire": True,
        }
    )
    assert ensured["ok"] is True
    assert ensured["spec"] == "gpu_h100"
    assert ensured["wait_attempts"] == 2
    assert ensured["keepalive"]["enabled"] is True
    assert ensured["keepalive"]["auto_delete_on_expire"] is True

    # Status surfaces active keepalive diagnostics on managed slot.
    client.active_runtimes_payload = {"runtimes": [{"name": ensured["runtime"]}]}
    monkeypatch.setattr(
        jupyter,
        "list_kernels",
        lambda _c, _rt, timeout_s=5: [{"id": "k1", "name": "python3", "execution_state": "idle"}],
    )
    st = service.handle_status({})
    assert st["managed_state"]["slots"]["gpu"]["keepalive"]["auto_delete_on_expire"] is True

    # Aggregate job list across all slots.
    monkeypatch.setattr(
        jobs,
        "list_jobs",
        lambda _c, rt: {"ok": True, "jobs": [{"job_id": "j1", "status": "running"}]},
    )
    all_jobs = service.handle_job({"action": "list", "all_slots": True})
    assert all_jobs["all_slots"] is True
    assert all_jobs["slots"]["gpu"]["jobs"][0]["job_id"] == "j1"

    # Deleting runtime cleanly cancels keepalive.
    service.handle_delete({"slot": "gpu"})
    assert service.lifecycle.describe_slot("gpu") == {}
    service.close()


def test_upload_packed_tarball_and_drive_auto_refresh(tmp_path: Path, monkeypatch):
    from colab_headless_mcp import drive

    service, client = _make_service(tmp_path)
    service.handle_ensure_runtime({"slot": "w1", "spec": "cpu"})
    monkeypatch.setattr(
        jupyter,
        "list_kernels",
        lambda _c, _rt, timeout_s=5: [{"id": "k1", "name": "python3", "execution_state": "idle"}],
    )

    src_dir = tmp_path / "code"
    src_dir.mkdir()
    (src_dir / "app.py").write_text("print('ok')\n", encoding="utf-8")

    uploaded_tar: list[str] = []
    monkeypatch.setattr(
        jupyter,
        "upload_file",
        lambda _c, _rt, lp, rp: (
            uploaded_tar.append(rp)
            or {"ok": True, "remote_path": rp, "bytes": Path(lp).stat().st_size}
        ),
    )
    packed = service.handle_upload(
        {"slot": "w1", "local_path": str(src_dir), "remote_path": "/tmp/app", "pack": True}
    )
    assert packed["ok"] is True
    assert packed["via"] == "tar.gz"
    assert packed["files"] == 1
    assert len(uploaded_tar) == 1
    assert any(
        "tarfile.open" in args["code"] for name, args in client.calls if name == "execute_code"
    )

    monkeypatch.setattr(
        drive,
        "mint_ephemeral_drive_token",
        lambda token_file, **_kw: drive.EphemeralDriveToken(
            access_token="tok",
            expiry="2026-12-12T18:00:00Z",
            ttl_seconds=3600,
            refreshed=True,
        ),
    )
    drv = service.handle_connect_drive(
        {"slot": "w1", "verify_quota": False, "auto_refresh_minutes": 45}
    )
    assert drv["auto_refresh"]["enabled"] is True
    assert service.lifecycle.describe_slot("w1")["drive_auto_refresh"]["every_minutes"] == 45

    # Verify background hot-refresh updates token without re-deploying colab_drive or about().
    ref_res = service._background_drive_refresh("w1", drv["runtime"], drv["session"], 2400)
    assert ref_res["token_expiry"] == "2026-12-12T18:00:00Z"
    last_code = [args["code"] for name, args in client.calls if name == "execute_code"][-1]
    assert "_deploy_colab_drive" not in last_code
    assert "_colab_drive.about()" not in last_code
    service.close()


def test_cli_v04_flags_end_to_end(tmp_path: Path, monkeypatch, capsys):
    from colab_headless_mcp import drive

    service, _ = _make_service(tmp_path)
    monkeypatch.setattr(
        jupyter,
        "list_kernels",
        lambda _c, _rt, timeout_s=5: [{"id": "k1", "name": "python3", "execution_state": "idle"}],
    )

    # ensure with wait-timeout, retry-interval, keepalive, auto-delete-on-expire
    assert (
        cli.main(
            [
                "ensure",
                "--slot",
                "c1",
                "--spec",
                "cpu",
                "--wait-timeout",
                "10",
                "--retry-interval",
                "2",
                "--keepalive",
                "15",
                "--auto-delete-on-expire",
            ],
            service=service,
        )
        == 0
    )
    ens = json.loads(capsys.readouterr().out)
    assert ens["keepalive"]["enabled"] is True
    assert ens["keepalive"]["keepalive_minutes"] == 15
    assert ens["keepalive"]["auto_delete_on_expire"] is True

    # exec --command --workdir
    assert (
        cli.main(
            ["exec", "--slot", "c1", "--command", "echo ok", "--workdir", "/tmp"],
            service=service,
        )
        == 0
    )
    ex = json.loads(capsys.readouterr().out)
    assert ex["ok"] is True

    # job start --command --post-command --delete-runtime-on-exit & job list --all-slots
    assert (
        cli.main(
            [
                "job",
                "start",
                "--slot",
                "c1",
                "--job-id",
                "cli-job",
                "--command",
                "echo hi",
                "--post-command",
                "echo post",
                "--delete-runtime-on-exit",
            ],
            service=service,
        )
        == 0
    )
    started = json.loads(capsys.readouterr().out)
    assert started["job_id"] == "cli-job"
    assert started["delete_runtime_on_exit"] is True

    monkeypatch.setattr(jobs, "list_jobs", lambda _c, _rt: {"ok": True, "jobs": []})
    assert cli.main(["job", "list", "--all-slots"], service=service) == 0
    listed = json.loads(capsys.readouterr().out)
    assert listed["all_slots"] is True
    assert "c1" in listed["slots"]

    # upload --pack & download --concurrency
    src_dir = tmp_path / "pkg_cli"
    src_dir.mkdir()
    (src_dir / "x.py").write_bytes(b"pass\n")
    monkeypatch.setattr(
        jupyter,
        "upload_file",
        lambda _c, _rt, lp, rp: {"ok": True, "remote_path": rp, "bytes": Path(lp).stat().st_size},
    )
    assert (
        cli.main(
            ["upload", "--slot", "c1", "--local", str(src_dir), "--remote", "/tmp/pkg", "--pack"],
            service=service,
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["via"] == "tar.gz"

    seen_dl: list[int] = []
    monkeypatch.setattr(
        jupyter,
        "download_directory",
        lambda _c, _rt, rp, lp, concurrency=4: (
            seen_dl.append(concurrency) or {"ok": True, "files": 0, "bytes": 0}
        ),
    )
    assert (
        cli.main(
            [
                "download",
                "--slot",
                "c1",
                "--remote",
                "/tmp/out",
                "--local",
                str(tmp_path / "out"),
                "-r",
                "--concurrency",
                "6",
            ],
            service=service,
        )
        == 0
    )
    assert seen_dl == [6]
    capsys.readouterr()

    # connect-drive --auto-refresh & auth-drive CLI dispatch
    monkeypatch.setattr(
        drive,
        "mint_ephemeral_drive_token",
        lambda token_file, **_kw: drive.EphemeralDriveToken(
            access_token="tok",
            expiry="2026-12-12T19:00:00Z",
            ttl_seconds=3600,
            refreshed=True,
        ),
    )
    assert (
        cli.main(
            [
                "connect-drive",
                "--slot",
                "c1",
                "--no-verify-quota",
                "--auto-refresh",
                "40",
            ],
            service=service,
        )
        == 0
    )
    drv_out = json.loads(capsys.readouterr().out)
    assert drv_out["auto_refresh"]["auto_refresh_minutes"] == 40
    assert drv_out["client_module"] == "colab_drive"

    auth_drive_called: list[bool] = []
    monkeypatch.setattr(
        cli.auth,
        "run_drive_pkce_login",
        lambda secret_path, manual=False, settings=None: (
            auth_drive_called.append(manual) or (tmp_path / "drive_token.json")
        ),
    )
    assert cli.main(["auth-drive", "--manual"], service=service) == 0
    assert auth_drive_called == [True]
    service.close()


def test_v05_kill_keep_runtime_watch_fleet_tail_and_slot_swap(tmp_path: Path, monkeypatch, capsys):
    service, client = _make_service(tmp_path)
    monkeypatch.setattr(
        jupyter,
        "list_kernels",
        lambda _c, _rt, timeout_s=5: [{"id": "k1", "name": "python3", "execution_state": "idle"}],
    )
    s_a = service.handle_ensure_runtime(
        {"slot": "slot-a", "spec": "gpu_l4", "keepalive_minutes": 30}
    )
    s_b = service.handle_ensure_runtime({"slot": "slot-b", "spec": "cpu"})
    client.active_runtimes_payload = {
        "runtimes": [{"name": s_a["runtime"]}, {"name": s_b["runtime"]}]
    }

    # Start job with delete_runtime_on="always", then kill with default keep_runtime=True.
    started = service.handle_job(
        {
            "action": "start",
            "slot": "slot-a",
            "job_id": "hot-job",
            "command": "echo hi",
            "delete_runtime_on": "always",
        }
    )
    assert started["delete_runtime_on"] == "always"
    assert service.lifecycle.describe_slot("slot-a")["auto_delete_policies"] == {
        "hot-job": "always"
    }

    killed = service.handle_job({"action": "kill", "slot": "slot-a", "job_id": "hot-job"})
    assert killed["keep_runtime"] is True
    assert killed["canceled_auto_delete"] is True
    assert "auto_delete_on_jobs" not in service.lifecycle.describe_slot("slot-a")

    # Dynamically re-attach watcher via action="watch".
    watched = service.handle_job(
        {
            "action": "watch",
            "slot": "slot-a",
            "job_id": "hot-job",
            "delete_runtime_on": "on_success",
        }
    )
    assert watched["delete_runtime_on"] == "on_success"
    assert service.lifecycle.describe_slot("slot-a")["auto_delete_policies"] == {
        "hot-job": "on_success"
    }

    # Swap slot-a and slot-b via ensure_runtime(rename_to=..., swap=True).
    swapped = service.handle_ensure_runtime({"slot": "slot-a", "rename_to": "slot-b", "swap": True})
    assert swapped["swapped"] is True
    assert swapped["slot"] == "slot-b"
    assert swapped["runtime"] == s_a["runtime"]
    assert service.lifecycle.describe_slot("slot-b")["auto_delete_policies"] == {
        "hot-job": "on_success"
    }

    # Fleet dashboard list with tail_lines=2 runs concurrently across slots.
    monkeypatch.setattr(
        jobs,
        "list_jobs",
        lambda _c, rt, tail_lines=0, tail_bytes=4096: {
            "ok": True,
            "jobs": [
                {
                    "job_id": f"j-{rt[-1]}",
                    "status": "running",
                    "log_tail_lines": ["line1", "line2"][-tail_lines:] if tail_lines else [],
                }
            ],
        },
    )
    fleet = service.handle_job({"action": "list", "all_slots": True, "tail_lines": 2})
    assert fleet["all_slots"] is True
    assert fleet["slots"]["slot-b"]["kernel_state"] == "idle"
    assert fleet["slots"]["slot-b"]["auto_delete_policies"] == {"hot-job": "on_success"}
    assert fleet["slots"]["slot-b"]["jobs"][0]["log_tail_lines"] == ["line1", "line2"]

    # CLI ensure --rename-to and job watch / list --tail-lines work end-to-end.
    assert (
        cli.main(["ensure", "--slot", "slot-b", "--rename-to", "slot-primary"], service=service)
        == 0
    )
    assert json.loads(capsys.readouterr().out)["slot"] == "slot-primary"
    assert (
        cli.main(
            [
                "job",
                "watch",
                "--slot",
                "slot-primary",
                "--job-id",
                "hot-job",
                "--delete-runtime-on",
                "never",
            ],
            service=service,
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["delete_runtime_on"] == "never"
    service.close()


def test_v07_require_slot_result_redaction_busy_secret_download_pack_and_cli_redaction(
    tmp_path: Path, monkeypatch, capsys
):
    # 1. COLAB_MCP_REQUIRE_SLOT blocks implicit default_slot calls.
    monkeypatch.setenv("COLAB_MCP_REQUIRE_SLOT", "1")
    settings = Settings.from_env(config_dir=tmp_path)
    assert settings.require_slot is True
    client = MockUpstreamClient()
    service = ColabService(
        settings=settings,
        client=client,  # type: ignore[arg-type]
        state=StateStore(settings.state_file, settings.state_lock_file),
    )
    with pytest.raises(ValueError, match="COLAB_MCP_REQUIRE_SLOT"):
        service.handle_ensure_runtime({"spec": "cpu"})
    with pytest.raises(ValueError, match="COLAB_MCP_REQUIRE_SLOT"):
        service.handle_exec({"code": "print(1)"})
    with pytest.raises(ValueError, match="COLAB_MCP_REQUIRE_SLOT"):
        service.handle_delete({})
    # status/list/all_slots job list stay allowed without slot.
    assert "daemon" in service.handle_status({})
    assert "managed_state" in service.handle_list({})
    assert service.handle_job({"action": "list", "all_slots": True})["all_slots"] is True

    # 2. new_session=True syncs lifecycle keepalive session.
    monkeypatch.setattr(
        jupyter,
        "list_kernels",
        lambda _c, _rt, timeout_s=5: [{"id": "k1", "name": "python3", "execution_state": "idle"}],
    )
    first = service.handle_ensure_runtime({"slot": "g1", "spec": "cpu", "keepalive_minutes": 10})
    orig_call = client.call_tool

    def new_ses_call(name: str, arguments=None, *, timeout_s=660):
        if name == "create_session":
            return {
                "text": "",
                "structured": {"name": f"{(arguments or {})['parent']}/sessions/s-v2"},
                "is_error": False,
            }
        return orig_call(name, arguments, timeout_s=timeout_s)

    client.call_tool = new_ses_call  # type: ignore[method-assign]
    renewed = service.handle_ensure_runtime({"slot": "g1", "spec": "cpu", "new_session": True})
    assert renewed["session"].endswith("/s-v2")
    assert renewed["session"] != first["session"]
    assert service.lifecycle._keepalives["g1"].session == renewed["session"]

    # 3. execute_in_session redacts structured['result'].
    def leaky_result(name: str, arguments=None, *, timeout_s=660):
        if name == "execute_code":
            return {
                "text": "",
                "structured": {
                    "stdout": "",
                    "stderr": "",
                    "result": {"tok": "ya29.super_leaked_result_token"},
                },
                "is_error": False,
            }
        return new_ses_call(name, arguments, timeout_s=timeout_s)

    client.call_tool = leaky_result  # type: ignore[method-assign]
    res = service.execute_in_session(renewed["session"], "x")
    assert "ya29.super_leaked_result_token" not in json.dumps(res["result"])

    # 4. handle_inject_secret fast-fails when kernel is busy.
    monkeypatch.setenv("COLAB_MCP_ALLOWED_ENV", "API_TOK")
    monkeypatch.setenv("API_TOK", "sec_val_12345")
    monkeypatch.setattr(
        jupyter,
        "list_kernels",
        lambda _c, _rt, timeout_s=5: [{"id": "k1", "name": "python3", "execution_state": "busy"}],
    )
    with pytest.raises(RuntimeError, match="currently busy"):
        service.handle_inject_secret({"slot": "g1", "name": "API_TOK"})

    # 5. download(pack=True) packs remotely, downloads, unpacks, and cleans remote tar.
    monkeypatch.setattr(
        jupyter,
        "list_kernels",
        lambda _c, _rt, timeout_s=5: [{"id": "k1", "name": "python3", "execution_state": "idle"}],
    )
    cleaned_remote: list[str] = []

    def pack_exec(name: str, arguments=None, *, timeout_s=660):
        if name == "execute_code":
            return {
                "text": "",
                "structured": {
                    "stdout": json.dumps({"files": 1, "raw_bytes": 5, "archive_bytes": 20}),
                    "stderr": "",
                },
                "is_error": False,
            }
        return new_ses_call(name, arguments, timeout_s=timeout_s)

    client.call_tool = pack_exec  # type: ignore[method-assign]
    monkeypatch.setattr(
        jupyter,
        "download_file",
        lambda _c, _rt, rp, lp: {"ok": True, "remote_path": rp, "local_path": lp, "bytes": 20},
    )
    monkeypatch.setattr(jupyter, "unpack_tar_gz_safe", lambda _arc, _dst: 1)
    monkeypatch.setattr(
        jupyter, "delete_remote_file", lambda _c, _rt, rp: cleaned_remote.append(rp) or True
    )
    packed_dl = service.handle_download(
        {"slot": "g1", "remote_path": "/tmp/out", "local_path": str(tmp_path / "out"), "pack": True}
    )
    assert packed_dl["ok"] is True
    assert packed_dl["via"] == "tar.gz"
    assert len(cleaned_remote) == 1

    # 6. CLI catches exceptions and redacts secrets in stderr.
    def boom(_args):
        raise RuntimeError("boom ya29.cli_secret_token_99999")

    monkeypatch.setattr(service, "handle_status", boom)
    rc = cli.main(["status"], service=service)
    assert rc == 1
    err_text = capsys.readouterr().err
    assert "ya29.cli_secret_token_99999" not in err_text
    assert "[REDACTED_ACCESS_TOKEN]" in err_text
    service.close()


def test_mcp_progress_notifications_and_cancellation(tmp_path: Path):
    import threading

    service, client = _make_service(tmp_path)
    orig_call = client.call_tool
    polling_started = threading.Event()

    def always_exhausted(name: str, arguments=None, *, timeout_s=660):
        if name == "create_runtime":
            polling_started.set()
            return {
                "text": "RESOURCE_EXHAUSTED: no GPU",
                "structured": None,
                "is_error": True,
            }
        return orig_call(name, arguments, timeout_s=timeout_s)

    client.call_tool = always_exhausted  # type: ignore[method-assign]
    out_buf = io.StringIO()
    server = McpStdioServer(service=service, stdout=out_buf)

    call_result: list[dict[str, Any] | None] = []

    def run_call() -> None:
        resp = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": "wait-1",
                "method": "tools/call",
                "params": {
                    "name": "ensure_runtime",
                    "arguments": {
                        "slot": "h100",
                        "spec": "gpu_h100",
                        "wait_timeout_seconds": 30,
                        "retry_interval_seconds": 5,
                    },
                    "_meta": {"progressToken": "prog-42"},
                },
            }
        )
        call_result.append(resp)

    t = threading.Thread(target=run_call)
    t.start()
    assert polling_started.wait(timeout=3.0) is True
    server.handle_message(
        {
            "jsonrpc": "2.0",
            "method": "notifications/cancelled",
            "params": {"requestId": "wait-1"},
        }
    )
    t.join(timeout=3.0)
    assert not t.is_alive()

    emitted = [json.loads(line) for line in out_buf.getvalue().splitlines() if line.strip()]
    assert any(
        msg.get("method") == "notifications/progress"
        and msg["params"]["progressToken"] == "prog-42"
        for msg in emitted
    )
    assert call_result[0] is not None
    assert call_result[0]["result"]["isError"] is True
    assert "Cancelled" in call_result[0]["result"]["content"][0]["text"]
    service.close()


RATE_LIMIT_TEXT = (
    "Quota exceeded for quota metric 'Execute Code requests' and limit 'Execute Code requests "
    "per minute per user' of service 'colaboratory.googleapis.com'"
)


@pytest.mark.parametrize(
    ("mode", "text"),
    [
        ("http_error", f"Colab MCP HTTP 429: {RATE_LIMIT_TEXT}"),
        ("is_error", RATE_LIMIT_TEXT),
        ("http_error", "RESOURCE_EXHAUSTED: rate limit hit"),
    ],
)
def test_execute_waits_out_rate_limit_without_using_continuations(
    tmp_path: Path, monkeypatch, mode: str, text: str
):
    monkeypatch.setattr(tools, "RATE_LIMIT_DELAYS_S", (0.0, 0.0))
    service, client = _make_service(tmp_path)
    answer = client.call_tool
    refusals = 2

    def limited(name: str, arguments: dict[str, Any] | None = None, *, timeout_s: int = 660):
        nonlocal refusals
        if name == "execute_code" and refusals > 0:
            refusals -= 1
            client.calls.append((name, dict(arguments or {})))
            if mode == "http_error":
                raise RuntimeError(text)
            return {"text": text, "structured": None, "is_error": True}
        return answer(name, arguments, timeout_s=timeout_s)

    monkeypatch.setattr(client, "call_tool", limited)
    progress: list[str] = []
    with bind_call_context(progress_cb=lambda _done, _total, msg: progress.append(msg)):
        res = service.execute_in_session("runtimes/r/sessions/s", "print(1)", max_continuations=1)

    assert res["ok"] is True
    assert res["continuations"] == 0
    sent = [args for name, args in client.calls if name == "execute_code"]
    assert len(sent) == 3
    assert len({args["executionId"] for args in sent}) == 1
    assert len(progress) == 2


def test_execute_reports_rate_limit_that_does_not_end_and_honours_cancel(
    tmp_path: Path, monkeypatch
):
    service, client = _make_service(tmp_path)

    def refused(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        raise RuntimeError(f"Colab MCP HTTP 429: {RATE_LIMIT_TEXT}")

    monkeypatch.setattr(client, "call_tool", refused)
    monkeypatch.setattr(tools, "RATE_LIMIT_DELAYS_S", (0.0,))
    with pytest.raises(RuntimeError, match="429"):
        service.execute_in_session("runtimes/r/sessions/s", "print(1)")

    monkeypatch.setattr(tools, "RATE_LIMIT_DELAYS_S", (60.0,))
    cancelled = threading.Event()
    cancelled.set()
    with bind_call_context(cancel_event=cancelled), pytest.raises(RequestCancelledError):
        service.execute_in_session("runtimes/r/sessions/s", "print(1)")


def test_paid_guard_refuses_new_runtime_until_user_agrees(tmp_path: Path, monkeypatch, capsys):
    monkeypatch.setenv("COLAB_MCP_REQUIRE_PAID_OK", "1")
    service, client = _make_service(tmp_path)

    def created() -> int:
        return sum(1 for name, _ in client.calls if name == "create_runtime")

    for create in (
        lambda: service.handle_ensure_runtime({"slot": "a"}),
        lambda: service.handle_exec({"slot": "a", "code": "print(1)"}),
        lambda: service.handle_job({"action": "start", "slot": "a", "code": "print(1)"}),
    ):
        with pytest.raises(PermissionError, match="PRO_PLUS"):
            create()
    assert created() == 0

    assert cli.main(["ensure", "--slot", "a", "--paid-ok"], service=service) == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True
    assert service.handle_exec({"slot": "a", "code": "print(1)"})["ok"] is True
    assert created() == 1


def test_paid_guard_free_none_and_unreadable_tiers(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("COLAB_MCP_REQUIRE_PAID_OK", "1")
    service, client = _make_service(tmp_path)
    answer = client.call_tool
    tier_resp: dict[str, Any] = {"text": "", "structured": None, "is_error": True}

    def with_tier(name: str, arguments: dict[str, Any] | None = None, *, timeout_s: int = 660):
        return (
            tier_resp
            if name == "get_subscription"
            else answer(name, arguments, timeout_s=timeout_s)
        )

    monkeypatch.setattr(client, "call_tool", with_tier)

    # Unreadable, empty, and unspecified tiers fail closed.
    for bad in (
        {"text": "", "structured": None, "is_error": True},
        {"text": "", "structured": {"tier": ""}, "is_error": False},
        {"text": "", "structured": {"tier": "SUBSCRIPTION_TIER_UNSPECIFIED"}, "is_error": False},
    ):
        tier_resp = bad
        with pytest.raises(PermissionError):
            service.handle_ensure_runtime({"slot": "a"})

    # Free / none tiers pass without paid_ok.
    for idx, free_tier in enumerate(("SUBSCRIPTION_TIER_FREE", "SUBSCRIPTION_TIER_NONE", "NONE")):
        tier_resp = {"text": "", "structured": {"tier": free_tier}, "is_error": False}
        assert service.handle_ensure_runtime({"slot": f"free-{idx}"})["ok"] is True


class _HeldJobRuntime:
    """Mock runtime whose hold_kernel start cell outlasts the start window."""

    def __init__(self, monkeypatch, client: MockUpstreamClient) -> None:
        self.meta: dict[str, Any] | None = None
        self.next_meta: dict[str, Any] | None = {"status": "running", "started_at": 2.0}
        self.cells: list[str] = []
        self.cleanups: list[str] = []
        self.main_kernel = "idle"
        self._answer = client.call_tool
        monkeypatch.setattr(client, "call_tool", self._call_tool)
        monkeypatch.setattr(jobs, "get_job_status", self._get_job_status)
        monkeypatch.setattr(jupyter, "list_kernels", self._list_kernels)
        monkeypatch.setattr(jupyter, "held_kernel_ids", lambda *_a: set(self.cells))
        monkeypatch.setattr(
            jupyter,
            "cleanup_idle_held_sessions",
            lambda _c, rt: self.cleanups.append(rt) or [],
        )

    def _list_kernels(self, *_args: Any, **_kw: Any) -> list[dict[str, Any]]:
        held = [{"id": cell, "execution_state": "busy"} for cell in self.cells]
        return [*held, {"id": "main", "execution_state": self.main_kernel}]

    def _get_job_status(self, *_args: Any, **_kw: Any) -> dict[str, Any]:
        if self.meta is None:
            raise FileNotFoundError("meta.json")
        return dict(self.meta)

    def _call_tool(
        self, name: str, arguments: dict[str, Any] | None = None, *, timeout_s: int = 660
    ) -> dict[str, Any]:
        if name == "execute_code" and timeout_s == tools.HOLD_START_WINDOW_S:
            self.cells.append(str((arguments or {})["session"]))
            self.meta = self.next_meta
            raise TimeoutError("The read operation timed out")
        return self._answer(name, arguments, timeout_s=timeout_s)


def test_held_job_uses_its_own_busy_kernel_and_leaves_the_main_kernel_free(
    tmp_path: Path, monkeypatch, capsys
):
    service, client = _make_service(tmp_path)
    runtime = _HeldJobRuntime(monkeypatch, client)
    start = ["job", "start", "--slot", "a", "--command", "sleep 9", "--hold-kernel"]
    progress: list[str] = []
    with bind_call_context(progress_cb=lambda _done, _total, msg: progress.append(msg)):
        assert cli.main([*start, "--job-id", "one"], service=service) == 0
    started = json.loads(capsys.readouterr().out)
    assert (started["status"], started["hold_kernel"]) == ("running", True)
    assert re.fullmatch(r"runtimes/rt-demo/sessions/held-[a-z0-9]{1,58}", started["session"])
    assert runtime.cells == [started["session"]]
    assert runtime.cleanups == [started["runtime"]]
    assert any("hold_kernel" in msg for msg in progress)

    assert service._probe_kernel_state(started["runtime"]) == "busy"
    assert service._main_kernel_busy(started["runtime"]) is False
    assert service._probe_main_kernel_state(started["runtime"]) == "idle"
    runtime.main_kernel = "busy"
    assert service._main_kernel_busy(started["runtime"]) is True
    assert service._probe_main_kernel_state(started["runtime"]) == "busy"
    runtime.main_kernel = "idle"
    assert service.handle_job({"action": "start", "slot": "a", "code": "print(1)"})["ok"] is True

    runtime.meta, runtime.next_meta = None, {"status": "running", "started_at": 3.0}
    assert cli.main([*start, "--job-id", "two"], service=service) == 0
    assert len(set(runtime.cells)) == 2

    # Kill also triggers best-effort idle held session cleanup.
    cleanups_before_kill = len(runtime.cleanups)
    assert (
        service.handle_job({"action": "kill", "slot": "a", "job_id": "one"})["runtime"]
        == started["runtime"]
    )
    assert len(runtime.cleanups) == cleanups_before_kill + 1


def test_held_job_does_not_take_old_metadata_as_its_start(tmp_path: Path, monkeypatch):
    service, client = _make_service(tmp_path)
    runtime = _HeldJobRuntime(monkeypatch, client)
    runtime.meta = runtime.next_meta = {"status": "succeeded", "started_at": 1.0}
    monkeypatch.setattr(tools, "HOLD_CONFIRM_TIMEOUT_S", 0.0)
    args = {"action": "start", "slot": "a", "code": "print(1)", "job_id": "x", "hold_kernel": True}
    with pytest.raises(RuntimeError, match="not confirmed"):
        service.handle_job(args)


def test_own_rules_become_server_instructions(tmp_path: Path, monkeypatch):
    rules = tmp_path / "rules.txt"

    def instructions() -> str | None:
        service, _ = _make_service(tmp_path / "cfg")
        answer = McpStdioServer(service).handle_message({"id": 1, "method": "initialize"})
        assert answer is not None
        return answer["result"].get("instructions")

    monkeypatch.delenv("COLAB_MCP_INSTRUCTIONS_FILE", raising=False)
    assert instructions() is None

    monkeypatch.setenv("COLAB_MCP_INSTRUCTIONS_FILE", str(rules))
    assert "cannot be read" in str(instructions())

    rules.write_text("   \n", encoding="utf-8")
    assert instructions() is None

    rules.write_text("Ask before using a paid GPU.\n", encoding="utf-8")
    assert instructions() == "Ask before using a paid GPU."

    rules.write_text("first rule\n" + "long text " * 900, encoding="utf-8")
    cut = str(instructions())
    assert len(cut) == INSTRUCTIONS_MAX_CHARS
    assert cut.startswith("first rule")
    assert f"Read the whole file first: {rules}]" in cut
