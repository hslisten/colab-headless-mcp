"""MCP tool implementations and schemas backed by `ColabService`."""

from __future__ import annotations

import base64
import contextlib
import http.client
import json
import threading
import time
import urllib.error
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from colab_headless_mcp import drive, jobs, jupyter, secrets
from colab_headless_mcp.auth import TokenManager
from colab_headless_mcp.client import ColabUpstreamClient
from colab_headless_mcp.config import (
    EXEC_STREAM_TIMEOUT_S,
    MAX_CONTINUATIONS_LIMIT,
    RUNTIME_RE,
    SESSION_RE,
    SPECS,
    Settings,
    parse_spec_candidates,
    redact_secrets,
    valid_specs_summary,
)
from colab_headless_mcp.state import StateStore, resolve_runtime_name, resolve_slot_key

_TRANSIENT_STREAM_MARKERS: tuple[str, ...] = (
    "timed out",
    "timeout",
    "incomplete",
    "incompleteread",
    "502",
    "503",
    "504",
    "deadline",
    "reset",
    "broken pipe",
    "remote end closed",
    "remotedisconnected",
    "unexpected eof",
    "eof",
)

_RETRYABLE_SPEC_MARKERS: tuple[str, ...] = (
    "precondition",
    "resource_exhausted",
    "quota",
    "unavailable",
    "capacity",
    "not available",
    "out of",
    "exhausted",
    "limit",
)


def _sanitize_runtimes_payload(payload: Any) -> Any:
    """Redact proxy JWT tokens (`connectionInfo.token`) before returning runtime listings."""
    if isinstance(payload, list):
        return [_sanitize_runtimes_payload(item) for item in payload]
    if isinstance(payload, dict):
        cleaned: dict[str, Any] = {}
        for key, value in payload.items():
            if key == "connectionInfo" and isinstance(value, dict):
                conn_copy = dict(value)
                if conn_copy.get("token"):
                    conn_copy["token"] = "[REDACTED]"
                cleaned[key] = conn_copy
            else:
                cleaned[key] = _sanitize_runtimes_payload(value)
        return cleaned
    if isinstance(payload, str):
        return redact_secrets(payload)
    return payload


def _extract_active_runtime_names(raw_active: Any) -> set[str] | None:
    """Extract active `runtimes/...` names from a structured `list_runtimes` payload."""
    items: list[Any] | None = None
    if isinstance(raw_active, dict) and isinstance(raw_active.get("runtimes"), list):
        items = raw_active["runtimes"]
    elif isinstance(raw_active, list):
        items = raw_active
    if items is None:
        return None
    names: set[str] = set()
    for item in items:
        if isinstance(item, dict) and isinstance(item.get("name"), str):
            names.add(item["name"])
    return names


def _is_transient_stream_error(message: str) -> bool:
    lowered = message.lower()
    return any(marker in lowered for marker in _TRANSIENT_STREAM_MARKERS)


def _is_retryable_spec_error(message: str) -> bool:
    lowered = message.lower()
    return any(marker in lowered for marker in _RETRYABLE_SPEC_MARKERS)


def _extract_runtime(res: dict[str, Any]) -> str | None:
    structured = res.get("structured")
    if isinstance(structured, dict):
        name = structured.get("name") or (structured.get("runtime") or {}).get("name")
        if isinstance(name, str) and name.startswith("runtimes/"):
            return name
    match = RUNTIME_RE.search(res.get("text", ""))
    return match.group(0) if match else None


def _extract_session(res: dict[str, Any]) -> str | None:
    structured = res.get("structured")
    if isinstance(structured, dict):
        name = structured.get("name") or (structured.get("session") or {}).get("name")
        if isinstance(name, str) and "/sessions/" in name:
            return name
    match = SESSION_RE.search(res.get("text", ""))
    return match.group(0) if match else None


def _validate_continuations(raw: Any) -> int:
    value = int(raw)
    if value < 1 or value > MAX_CONTINUATIONS_LIMIT:
        raise ValueError(
            f"max_continuations must be between 1 and {MAX_CONTINUATIONS_LIMIT}, got {value}"
        )
    return value


class ColabService:
    """Stateful orchestrator implementing every MCP tool and CLI operation."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        tokens: TokenManager | None = None,
        client: ColabUpstreamClient | None = None,
        state: StateStore | None = None,
    ) -> None:
        self.settings = Settings.from_env() if settings is None else settings
        self.tokens = TokenManager(self.settings) if tokens is None else tokens
        self.client = (
            ColabUpstreamClient(self.tokens, endpoint=self.settings.endpoint)
            if client is None
            else client
        )
        self.state = (
            StateStore(self.settings.state_file, self.settings.state_lock_file)
            if state is None
            else state
        )
        self._slot_locks_guard = threading.Lock()
        self._slot_locks: dict[str, threading.RLock] = {}

    def _slot_lock(self, slot_key: str) -> threading.RLock:
        key = slot_key.strip() or "__default__"
        with self._slot_locks_guard:
            lock = self._slot_locks.get(key)
            if lock is None:
                lock = threading.RLock()
                self._slot_locks[key] = lock
            return lock

    def _resolve_lock_key(self, slot: str | None, spec: str = "auto") -> str:
        if slot and slot.strip():
            return slot.strip()
        reg = self.state.load()
        _, is_alias = parse_spec_candidates(spec)
        return resolve_slot_key(reg, None, "auto" if is_alias else spec)

    def _eligible_specs_set(self) -> set[str] | None:
        res = self.client.call_tool("list_runtime_specs", {}, timeout_s=60)
        obj = res.get("structured")
        if not isinstance(obj, dict):
            return None
        raw_list = (
            obj.get("runtimeSpecs") or obj.get("eligibleRuntimeSpecs") or obj.get("specs") or []
        )
        if not isinstance(raw_list, list):
            return None
        eligible: set[str] = set()
        for key, target in SPECS.items():
            for item in raw_list:
                if not isinstance(item, dict) or item.get("eligible") is not True:
                    continue
                spec_obj = item.get("runtimeSpec") or item.get("key") or item
                if (
                    str(spec_obj.get("accelerator", "")).upper() == target["accelerator"]
                    and str(spec_obj.get("shape", "")).upper() == target["shape"]
                    and str(spec_obj.get("variant", "")).upper() == target["variant"]
                ):
                    eligible.add(key)
                    break
        return eligible

    def _resolve_candidate_specs(self, spec: str) -> list[str]:
        candidates, filter_by_eligible = parse_spec_candidates(spec)
        if not filter_by_eligible:
            return list(candidates)
        eligible = self._eligible_specs_set()
        if eligible is None:
            return ["gpu_t4"] if "gpu_t4" in candidates else [candidates[-1]]
        filtered = [cand for cand in candidates if cand in eligible]
        if filtered:
            return filtered
        return ["gpu_t4"] if "gpu_t4" in candidates else [candidates[-1]]

    def _probe_kernel_state(self, runtime_name: str) -> str:
        try:
            kernels = jupyter.list_kernels(self.client, runtime_name, timeout_s=5)
        except Exception:
            return "unknown"
        if not kernels:
            return "none"
        states = [str(k.get("execution_state", "unknown")) for k in kernels]
        if "busy" in states:
            return "busy"
        if "starting" in states:
            return "starting"
        if "idle" in states:
            return "idle"
        return states[0]

    def _enrich_managed_state(
        self,
        registry: dict[str, Any],
        *,
        include_kernel_state: bool = True,
        active_runtime_names: set[str] | None = None,
    ) -> dict[str, Any]:
        now = time.time()
        raw_slots = registry.get("slots") or {}
        enriched_slots: dict[str, Any] = {}
        for slot_name, entry in raw_slots.items():
            if not isinstance(entry, dict):
                continue
            item = dict(entry)
            created_at = item.get("created_at")
            if isinstance(created_at, (int, float)):
                item["uptime_minutes"] = round(max(0.0, (now - float(created_at)) / 60.0), 1)
            updated_at = item.get("updated_at")
            if isinstance(updated_at, (int, float)):
                item["idle_minutes"] = round(max(0.0, (now - float(updated_at)) / 60.0), 1)
            rt_name = str(item.get("runtime", ""))
            is_stale = active_runtime_names is not None and bool(rt_name) and (
                rt_name not in active_runtime_names
            )
            if active_runtime_names is not None:
                item["stale"] = is_stale
            if is_stale:
                item["kernel_state"] = "terminated"
            elif include_kernel_state and rt_name:
                item["kernel_state"] = self._probe_kernel_state(rt_name)
            enriched_slots[slot_name] = item
        return {
            "default_slot": registry.get("default_slot", ""),
            "slots": enriched_slots,
        }

    def _resolve_session_for_runtime(
        self,
        runtime_name: str,
        *,
        slot: str | None = None,
    ) -> str:
        """Resolve or create a Jupyter session on an existing runtime without spawning a new VM."""
        reg = self.state.load()
        slots = reg.get("slots") or {}
        if slot and slot.strip():
            entry = slots.get(slot.strip())
            if isinstance(entry, dict) and entry.get("runtime") == runtime_name:
                cached = str(entry.get("session") or "")
                if cached:
                    return cached
        for entry in slots.values():
            if isinstance(entry, dict) and entry.get("runtime") == runtime_name:
                cached = str(entry.get("session") or "")
                if cached:
                    return cached
        if not self._runtime_alive(runtime_name):
            raise RuntimeError(f"Runtime {runtime_name} is not active")
        ses_res = self.client.call_tool("create_session", {"parent": runtime_name}, timeout_s=120)
        session_name = _extract_session(ses_res)
        if not session_name:
            raise RuntimeError(f"create_session on {runtime_name} failed: {ses_res['text'][:300]}")
        return session_name

    def _runtime_alive(self, runtime_name: str) -> bool:
        try:
            res = self.client.call_tool("get_runtime", {"name": runtime_name}, timeout_s=30)
            return not res["is_error"]
        except Exception:
            return False

    def ensure_runtime_and_session(
        self,
        *,
        spec: str = "auto",
        new_session: bool = False,
        slot: str | None = None,
    ) -> dict[str, Any]:
        requested_candidates, is_alias = parse_spec_candidates(spec)
        lock_key = self._resolve_lock_key(slot, spec)
        with self._slot_lock(lock_key):
            return self._ensure_runtime_and_session_locked(
                spec=spec,
                new_session=new_session,
                slot=slot,
                requested_candidates=requested_candidates,
                is_alias=is_alias,
            )

    def _ensure_runtime_and_session_locked(
        self,
        *,
        spec: str,
        new_session: bool,
        slot: str | None,
        requested_candidates: tuple[str, ...],
        is_alias: bool,
    ) -> dict[str, Any]:
        reg = self.state.load()
        slots = reg.get("slots") or {}
        slot_key = resolve_slot_key(reg, slot, "auto" if is_alias else spec)
        entry = dict(slots.get(slot_key) or {})
        cached_rt = entry.get("runtime")
        cached_session = entry.get("session")
        cached_spec = entry.get("spec")

        if cached_rt and self._runtime_alive(cached_rt):
            spec_matches = is_alias or (cached_spec in requested_candidates)
            if not spec_matches:
                raise ValueError(
                    f"Slot {slot_key!r} already holds active runtime {cached_rt} "
                    f"(spec={cached_spec!r}), cannot switch to {spec!r} in place without "
                    "orphaning the running VM. Pass spec='auto', delete the slot first, "
                    "or choose a different slot."
                )
            if cached_session and not new_session:
                def _touch(current: dict[str, Any]) -> None:
                    cur_slots = current.setdefault("slots", {})
                    updated = dict(cur_slots.get(slot_key) or entry)
                    updated["updated_at"] = time.time()
                    cur_slots[slot_key] = updated
                    if not current.get("default_slot"):
                        current["default_slot"] = slot_key

                self.state.update(_touch)
                return {
                    "ok": True,
                    "slot": slot_key,
                    "runtime": cached_rt,
                    "session": cached_session,
                    "spec": cached_spec,
                    "reused_runtime": True,
                    "reused_session": True,
                }

            ses_res = self.client.call_tool("create_session", {"parent": cached_rt}, timeout_s=120)
            session_name = _extract_session(ses_res)
            if not session_name:
                raise RuntimeError(
                    f"Failed to create session on {cached_rt}: {ses_res['text'][:300]}"
                )

            def _set_session(current: dict[str, Any]) -> None:
                cur_slots = current.setdefault("slots", {})
                updated = dict(cur_slots.get(slot_key) or entry)
                updated["session"] = session_name
                updated["updated_at"] = time.time()
                cur_slots[slot_key] = updated
                if not current.get("default_slot"):
                    current["default_slot"] = slot_key

            self.state.update(_set_session)
            return {
                "ok": True,
                "slot": slot_key,
                "runtime": cached_rt,
                "session": session_name,
                "spec": cached_spec,
                "reused_runtime": True,
                "reused_session": False,
            }

        candidates = self._resolve_candidate_specs(spec)
        fallback_attempts: list[dict[str, str]] = []
        chosen_spec: str | None = None
        runtime_name: str | None = None

        for index, cand in enumerate(candidates):
            try:
                rt_res = self.client.call_tool(
                    "create_runtime",
                    {"requestId": str(uuid.uuid4()), "runtime": {"runtimeSpec": SPECS[cand]}},
                    timeout_s=300,
                )
                extracted = _extract_runtime(rt_res)
                if extracted:
                    chosen_spec = cand
                    runtime_name = extracted
                    break
                err_detail = redact_secrets(rt_res["text"][:400])
            except Exception as exc:
                err_detail = redact_secrets(str(exc)[:400])

            fallback_attempts.append({"spec": cand, "error": err_detail})
            has_more = index + 1 < len(candidates)
            if not has_more:
                break
            if len(candidates) > 1 and _is_retryable_spec_error(err_detail):
                continue
            # For explicit comma-separated fallback lists, continue on any create failure.
            if not is_alias and len(candidates) > 1:
                continue
            break

        if not runtime_name or not chosen_spec:
            if len(fallback_attempts) == 1:
                only = fallback_attempts[0]
                raise RuntimeError(f"create_runtime ({only['spec']}) failed: {only['error']}")
            summary = "; ".join(f"{a['spec']}: {a['error']}" for a in fallback_attempts)
            raise RuntimeError(f"create_runtime failed for all candidates ({summary})")

        ses_res = self.client.call_tool("create_session", {"parent": runtime_name}, timeout_s=120)
        session_name = _extract_session(ses_res)
        if not session_name:
            raise RuntimeError(f"create_session on {runtime_name} failed: {ses_res['text'][:400]}")

        now = time.time()

        def _register(current: dict[str, Any]) -> None:
            cur_slots = current.setdefault("slots", {})
            cur_slots[slot_key] = {
                "runtime": runtime_name,
                "session": session_name,
                "spec": chosen_spec,
                "created_at": now,
                "updated_at": now,
            }
            if not current.get("default_slot") or current["default_slot"] not in cur_slots:
                current["default_slot"] = slot_key

        self.state.update(_register)
        result: dict[str, Any] = {
            "ok": True,
            "slot": slot_key,
            "runtime": runtime_name,
            "session": session_name,
            "spec": chosen_spec,
            "reused_runtime": False,
            "reused_session": False,
        }
        if fallback_attempts:
            result["fallback_attempts"] = fallback_attempts
        return result

    def execute_in_session(
        self,
        session_name: str,
        code: str,
        *,
        max_continuations: int = 6,
        redact_values: tuple[str, ...] = (),
        stream_timeout_s: int = EXEC_STREAM_TIMEOUT_S,
        _retry_delay_s: float = 1.0,
    ) -> dict[str, Any]:
        continuations = _validate_continuations(max_continuations)
        execution_id = str(uuid.uuid4())
        stdout_parts: list[str] = []
        stderr_parts: list[str] = []

        for attempt in range(continuations):
            try:
                res = self.client.call_tool(
                    "execute_code",
                    {"session": session_name, "executionId": execution_id, "code": code},
                    timeout_s=stream_timeout_s,
                )
            except (
                TimeoutError,
                OSError,
                http.client.HTTPException,
                urllib.error.URLError,
                RuntimeError,
            ) as exc:
                message = f"{type(exc).__name__}: {exc}"
                if _is_transient_stream_error(message) and attempt + 1 < continuations:
                    if _retry_delay_s > 0:
                        time.sleep(min(3.0, _retry_delay_s * (attempt + 1)))
                    continue
                raise RuntimeError(redact_secrets(str(exc), redact_values)) from exc

            structured = res.get("structured") or {}
            if res["is_error"] and not structured:
                err_text = res.get("text", "")
                if _is_transient_stream_error(err_text) and attempt + 1 < continuations:
                    if _retry_delay_s > 0:
                        time.sleep(min(3.0, _retry_delay_s * (attempt + 1)))
                    continue
            if structured.get("stdout"):
                stdout_parts.append(redact_secrets(str(structured["stdout"]), redact_values))
            elif res.get("text") and not structured:
                stdout_parts.append(redact_secrets(res["text"], redact_values))
            if structured.get("stderr"):
                stderr_parts.append(redact_secrets(str(structured["stderr"]), redact_values))

            exec_error = structured.get("executionError")
            if isinstance(exec_error, str):
                exec_error = redact_secrets(exec_error, redact_values)
            elif isinstance(exec_error, dict):
                exec_error = {
                    k: redact_secrets(str(v), redact_values) if isinstance(v, str) else v
                    for k, v in exec_error.items()
                }

            return {
                "ok": not bool(exec_error) and not res["is_error"],
                "stdout": "".join(stdout_parts),
                "stderr": "".join(stderr_parts),
                "result": structured.get("result"),
                "error": exec_error,
                "truncated": bool(structured.get("outputTruncated")),
                "continuations": attempt,
            }

        raise RuntimeError(f"execute_code exceeded {continuations} continuation windows")

    # ------------------------------------------------------------------
    # Tool handlers
    # ------------------------------------------------------------------

    def handle_status(self, _args: dict[str, Any]) -> dict[str, Any]:
        sub = self.client.call_tool("get_subscription", {}, timeout_s=60)
        specs = self.client.call_tool("list_runtime_specs", {}, timeout_s=60)
        runtimes = self.client.call_tool("list_runtimes", {}, timeout_s=60)
        raw_active = runtimes["structured"] or runtimes["text"]
        active_names = _extract_active_runtime_names(raw_active)
        return {
            "subscription": sub["structured"] or sub["text"],
            "specs": specs["structured"] or specs["text"],
            "active_runtimes": _sanitize_runtimes_payload(raw_active),
            "managed_state": self._enrich_managed_state(
                self.state.load(),
                active_runtime_names=active_names,
            ),
        }

    def handle_ensure_runtime(self, args: dict[str, Any]) -> dict[str, Any]:
        spec = str(args.get("spec", "auto")).strip() or "auto"
        new_session = bool(args.get("new_session", False))
        slot = args.get("slot")
        return self.ensure_runtime_and_session(
            spec=spec,
            new_session=new_session,
            slot=str(slot) if slot else None,
        )

    def handle_exec(self, args: dict[str, Any]) -> dict[str, Any]:
        code = str(args.get("code", ""))
        if not code.strip():
            raise ValueError("'code' must be non-empty")
        spec = str(args.get("spec", "auto")).strip() or "auto"
        slot = args.get("slot")
        keep = bool(args.get("keep", True))
        max_continuations = _validate_continuations(args.get("max_continuations", 6))

        ensured = self.ensure_runtime_and_session(
            spec=spec,
            new_session=False,
            slot=str(slot) if slot else None,
        )
        runtime_name = ensured["runtime"]
        session_name = ensured["session"]
        slot_key = ensured["slot"]

        exec_res = self.execute_in_session(
            session_name,
            code,
            max_continuations=max_continuations,
        )
        exec_res.update(
            {
                "slot": slot_key,
                "runtime": runtime_name,
                "session": session_name,
                "spec": ensured["spec"],
                "kept": keep,
            }
        )
        if not keep:
            try:
                self.client.call_tool("delete_runtime", {"name": runtime_name}, timeout_s=60)
            finally:
                self.state.update(lambda reg: (reg.get("slots") or {}).pop(slot_key, None))
        return exec_res

    def handle_run_script(self, args: dict[str, Any]) -> dict[str, Any]:
        script_path = Path(str(args.get("path", ""))).expanduser().resolve()
        if not script_path.is_file():
            raise FileNotFoundError(f"Script not found: {script_path}")
        script_args = [str(x) for x in (args.get("args") or [])]
        source = script_path.read_text(encoding="utf-8")
        b64_source = base64.b64encode(source.encode("utf-8")).decode("ascii")
        wrapper = (
            "import base64, os, runpy, sys, tempfile\n"
            f"_src = base64.b64decode({b64_source!r}).decode('utf-8')\n"
            "with tempfile.NamedTemporaryFile('w', suffix='.py', delete=False, "
            "encoding='utf-8') as _f:\n"
            "    _f.write(_src)\n"
            "    _path = _f.name\n"
            "try:\n"
            f"    sys.argv = [_path, *{script_args!r}]\n"
            "    runpy.run_path(_path, run_name='__main__')\n"
            "finally:\n"
            "    try:\n"
            "        os.unlink(_path)\n"
            "    except OSError:\n"
            "        pass\n"
        )
        return self.handle_exec(
            {
                "code": wrapper,
                "spec": args.get("spec", "auto"),
                "slot": args.get("slot"),
                "keep": args.get("keep", True),
                "max_continuations": args.get("max_continuations", 6),
            }
        )

    def handle_upload(self, args: dict[str, Any]) -> dict[str, Any]:
        runtime_name = resolve_runtime_name(self.state, args.get("runtime"), args.get("slot"))
        local_path = str(args["local_path"])
        remote_path = str(args["remote_path"])
        recursive = bool(args.get("recursive", False))
        raw_exclude = args.get("exclude")
        exclude = [str(p) for p in raw_exclude] if raw_exclude is not None else None
        src = Path(local_path).expanduser().resolve()
        if src.is_dir():
            if not recursive:
                raise ValueError(
                    f"{src} is a directory; pass recursive=true to upload directories"
                )
            return jupyter.upload_directory(
                self.client,
                runtime_name,
                local_path,
                remote_path,
                exclude=exclude,
            )
        return jupyter.upload_file(self.client, runtime_name, local_path, remote_path)

    def handle_download(self, args: dict[str, Any]) -> dict[str, Any]:
        runtime_name = resolve_runtime_name(self.state, args.get("runtime"), args.get("slot"))
        remote_path = str(args["remote_path"])
        local_path = str(args["local_path"])
        if bool(args.get("recursive", False)):
            return jupyter.download_directory(self.client, runtime_name, remote_path, local_path)
        return jupyter.download_file(self.client, runtime_name, remote_path, local_path)

    def handle_inspect(self, args: dict[str, Any]) -> dict[str, Any]:
        action = str(args.get("action", "kernel")).strip().lower() or "kernel"
        runtime_name = resolve_runtime_name(self.state, args.get("runtime"), args.get("slot"))
        if action == "kernel":
            kernels = jupyter.list_kernels(self.client, runtime_name)
            return {
                "ok": True,
                "runtime": runtime_name,
                "action": "kernel",
                "kernels": kernels,
            }
        if action == "interrupt":
            kernel_id = str(args["kernel_id"]) if args.get("kernel_id") else None
            return jupyter.interrupt_kernel(self.client, runtime_name, kernel_id=kernel_id)
        if action == "restart":
            kernel_id = str(args["kernel_id"]) if args.get("kernel_id") else None
            return jupyter.restart_kernel(self.client, runtime_name, kernel_id=kernel_id)
        if action == "ls":
            remote_path = str(args.get("remote_path", "/content") or "/content")
            res = jupyter.list_remote_dir(self.client, runtime_name, remote_path)
            res["runtime"] = runtime_name
            res["action"] = "ls"
            return res
        if action == "tail":
            remote_path = str(args.get("remote_path", "")).strip()
            if not remote_path:
                raise ValueError("action='tail' requires 'remote_path'")
            tail_bytes = int(args.get("tail_bytes", 8192))
            offset_arg = args.get("offset")
            if offset_arg is not None:
                res = jupyter.read_remote_range(
                    self.client,
                    runtime_name,
                    remote_path,
                    offset=int(offset_arg),
                    max_bytes=tail_bytes,
                )
            else:
                res = jupyter.tail_remote_file(
                    self.client, runtime_name, remote_path, tail_bytes=tail_bytes
                )
            res["runtime"] = runtime_name
            res["action"] = "tail"
            return res
        raise ValueError(
            f"Unknown inspect action {action!r}; "
            "expected one of: kernel, ls, tail, interrupt, restart"
        )

    def handle_job(self, args: dict[str, Any]) -> dict[str, Any]:
        action = str(args.get("action", "")).strip().lower()
        if action == "start":
            code = str(args.get("code", ""))
            path_arg = args.get("path")
            if path_arg:
                script_path = Path(str(path_arg)).expanduser().resolve()
                if not script_path.is_file():
                    raise FileNotFoundError(f"Script not found: {script_path}")
                code = script_path.read_text(encoding="utf-8")
            if not code.strip():
                raise ValueError("action='start' requires non-empty 'code' or 'path'")
            job_id = (
                jobs.validate_job_id(str(args["job_id"]))
                if args.get("job_id")
                else jobs.generate_job_id()
            )
            script_args = [str(x) for x in (args.get("args") or [])]
            workdir = str(args["workdir"]) if args.get("workdir") else None
            spec = str(args.get("spec", "auto")).strip() or "auto"
            slot = args.get("slot")
            slot_str = str(slot) if slot else None
            with self._slot_lock(self._resolve_lock_key(slot_str, spec)):
                ensured = self.ensure_runtime_and_session(
                    spec=spec,
                    new_session=False,
                    slot=slot_str,
                )
                if self._probe_kernel_state(ensured["runtime"]) == "busy":
                    raise RuntimeError(
                        f"Main Jupyter kernel on {ensured['runtime']} is currently busy; "
                        "wait for it to finish or use a separate slot before starting a new job."
                    )
                start_code = jobs.build_job_start_code(
                    job_id, code, script_args=script_args, workdir=workdir
                )
                exec_res = self.execute_in_session(
                    ensured["session"], start_code, max_continuations=1
                )
            if not exec_res["ok"]:
                detail = exec_res["stderr"] or exec_res["error"] or "failed to launch job"
                raise RuntimeError(f"Failed to start detached job {job_id!r}: {detail}")
            meta: dict[str, Any] = {}
            with contextlib.suppress(json.JSONDecodeError):
                meta = json.loads(exec_res["stdout"].strip())
            meta.update(
                {
                    "ok": True,
                    "job_id": meta.get("job_id") or job_id,
                    "slot": ensured["slot"],
                    "runtime": ensured["runtime"],
                    "session": ensured["session"],
                    "spec": ensured["spec"],
                }
            )
            return meta

        runtime_name = resolve_runtime_name(self.state, args.get("runtime"), args.get("slot"))
        if action == "list":
            res = jobs.list_jobs(self.client, runtime_name)
            res["runtime"] = runtime_name
            return res

        job_id_raw = str(args.get("job_id", "")).strip()
        if not job_id_raw:
            raise ValueError(f"action={action!r} requires 'job_id'")
        job_id = jobs.validate_job_id(job_id_raw)

        if action == "status":
            tail_bytes = int(args.get("tail_bytes", 4096))
            res = jobs.get_job_status(self.client, runtime_name, job_id, tail_bytes=tail_bytes)
            res["runtime"] = runtime_name
            return res
        if action == "logs":
            tail_bytes = int(args.get("tail_bytes", 16384))
            offset_arg = args.get("offset")
            offset = int(offset_arg) if offset_arg is not None else None
            res = jobs.get_job_logs(
                self.client,
                runtime_name,
                job_id,
                tail_bytes=tail_bytes,
                offset=offset,
            )
            res["runtime"] = runtime_name
            return res
        if action == "kill":
            force = bool(args.get("force", False))
            slot = args.get("slot")
            slot_str = str(slot) if slot else None
            lock_key = slot_str or runtime_name
            with self._slot_lock(lock_key):
                if self._probe_kernel_state(runtime_name) == "busy":
                    raise RuntimeError(
                        f"Main Jupyter kernel on {runtime_name} is currently busy; "
                        "interrupt it via colab_inspect(action='interrupt') or wait before killing "
                        f"job {job_id!r}."
                    )
                session_name = self._resolve_session_for_runtime(
                    runtime_name,
                    slot=slot_str,
                )
                kill_code = jobs.build_job_kill_code(job_id, force=force)
                exec_res = self.execute_in_session(session_name, kill_code, max_continuations=1)
            if not exec_res["ok"]:
                detail = exec_res["stderr"] or exec_res["error"] or "failed to kill job"
                raise RuntimeError(f"Failed to kill job {job_id!r}: {detail}")
            parsed: dict[str, Any] = {"ok": True, "job_id": job_id}
            with contextlib.suppress(json.JSONDecodeError):
                parsed = json.loads(exec_res["stdout"].strip())
            parsed["runtime"] = runtime_name
            return parsed

        raise ValueError(
            f"Unknown job action {action!r}; expected one of: start, status, logs, list, kill"
        )

    def handle_bootstrap_drive(self, args: dict[str, Any]) -> dict[str, Any]:
        remote = drive.validate_remote_name(str(args.get("remote", "gdrive")) or "gdrive")
        min_ttl_raw = args.get("min_ttl_seconds")
        min_ttl_seconds = (
            drive.DEFAULT_MIN_TOKEN_TTL_S if min_ttl_raw is None else max(0, int(min_ttl_raw))
        )
        force_refresh = bool(args.get("force_refresh", False))
        verify_quota = bool(args.get("verify_quota", True))
        cfg = drive.mint_ephemeral_rclone_token(
            remote,
            self.settings.rclone_conf_file,
            min_ttl_seconds=min_ttl_seconds,
            force_refresh=force_refresh,
        )
        spec = str(args.get("spec", "auto")).strip() or "auto"
        slot = args.get("slot")
        slot_str = str(slot) if slot else None
        with self._slot_lock(self._resolve_lock_key(slot_str, spec)):
            ensured = self.ensure_runtime_and_session(
                spec=spec,
                new_session=False,
                slot=slot_str,
            )
            if self._probe_kernel_state(ensured["runtime"]) == "busy":
                raise RuntimeError(
                    f"Main Jupyter kernel on {ensured['runtime']} is currently busy; cannot "
                    "inject Drive token into a blocked kernel. Use `colab_job` for long tasks "
                    "so the main kernel stays idle for live token refreshes."
                )
            bootstrap_code = drive.build_drive_bootstrap_code(
                cfg.remote,
                cfg.sanitized_token,
                cfg.scope,
                team_drive=cfg.team_drive,
                root_folder_id=cfg.root_folder_id,
                verify_quota=verify_quota,
            )
            exec_res = self.execute_in_session(
                ensured["session"],
                bootstrap_code,
                max_continuations=1,
                redact_values=(cfg.raw_access_token, cfg.sanitized_token),
            )
        if not exec_res["ok"]:
            detail = redact_secrets(
                str(exec_res["stderr"] or exec_res["error"] or "unknown error"),
                (cfg.raw_access_token, cfg.sanitized_token),
            )
            raise RuntimeError(f"Drive bootstrap failed in Colab: {detail}")
        quota_text = exec_res["stdout"].strip() if verify_quota else cfg.local_drive_quota
        out: dict[str, Any] = {
            "ok": True,
            "slot": ensured["slot"],
            "runtime": ensured["runtime"],
            "session": ensured["session"],
            "remote": cfg.remote,
            "mode": "ephemeral_access_token_in_ram_only",
            "rclone_config": drive.EPHEMERAL_SHM_RCLONE_CONF,
            "token_expiry": cfg.expiry,
            "ttl_seconds": cfg.ttl_seconds,
            "token_refreshed": cfg.refreshed,
            "verified_remote_quota": verify_quota,
        }
        if quota_text:
            out["drive_quota"] = quota_text
        return out

    def handle_inject_secret(self, args: dict[str, Any]) -> dict[str, Any]:
        env_name, secret_value = secrets.resolve_allowlisted_secret(str(args.get("name", "")))
        spec = str(args.get("spec", "auto")).strip() or "auto"
        slot = args.get("slot")
        slot_str = str(slot) if slot else None
        with self._slot_lock(self._resolve_lock_key(slot_str, spec)):
            ensured = self.ensure_runtime_and_session(
                spec=spec,
                new_session=False,
                slot=slot_str,
            )
            inject_code = secrets.build_secret_inject_code(env_name, secret_value)
            exec_res = self.execute_in_session(
                ensured["session"],
                inject_code,
                max_continuations=1,
                redact_values=(secret_value,),
            )
        if not exec_res["ok"]:
            raise RuntimeError(f"Failed to inject secret {env_name!r} into Colab session")
        return {
            "ok": True,
            "slot": ensured["slot"],
            "runtime": ensured["runtime"],
            "session": ensured["session"],
            "injected": f"{env_name} (in-memory only)",
        }

    def handle_list(self, args: dict[str, Any]) -> dict[str, Any]:
        res = self.client.call_tool("list_runtimes", {}, timeout_s=60)
        raw_active = res["structured"] or res["text"]
        active_names = _extract_active_runtime_names(raw_active)
        pruned_slots: list[str] = []
        if bool(args.get("prune_stale", False)) and active_names is not None:

            def _prune(current: dict[str, Any]) -> list[str]:
                cur_slots = current.get("slots") or {}
                dead = [
                    k
                    for k, v in list(cur_slots.items())
                    if isinstance(v, dict) and v.get("runtime") not in active_names
                ]
                for key in dead:
                    cur_slots.pop(key, None)
                return dead

            pruned_slots = self.state.update(_prune)
        out: dict[str, Any] = {
            "active_runtimes": _sanitize_runtimes_payload(raw_active),
            "managed_state": self._enrich_managed_state(
                self.state.load(),
                active_runtime_names=active_names,
            ),
        }
        if pruned_slots:
            out["pruned_slots"] = pruned_slots
        return out

    def handle_delete(self, args: dict[str, Any]) -> dict[str, Any]:
        target = args.get("runtime")
        slot = args.get("slot")
        slot_str = str(slot) if slot else None
        runtime_name = resolve_runtime_name(
            self.state,
            str(target) if target else None,
            slot_str,
        )
        with self._slot_lock(slot_str or runtime_name):
            res = self.client.call_tool("delete_runtime", {"name": runtime_name}, timeout_s=60)
            invalidate = getattr(self.client, "invalidate_connection_info", None)
            if callable(invalidate):
                invalidate(runtime_name)

            def _remove(current: dict[str, Any]) -> list[str]:
                cur_slots = current.get("slots") or {}
                removed = [
                    k for k, v in list(cur_slots.items()) if v.get("runtime") == runtime_name
                ]
                for key in removed:
                    cur_slots.pop(key, None)
                return removed

            removed_slots = self.state.update(_remove)
        return {
            "ok": not res["is_error"],
            "deleted": runtime_name,
            "removed_slots": removed_slots,
            "detail": res["text"] or "deleted",
        }

    def tool_registry(self) -> dict[str, dict[str, Any]]:
        """Return complete MCP tool metadata + bound handler dispatch map."""
        specs_text = valid_specs_summary()
        return {
            "colab_status": {
                "title": "Check Colab subscription, eligible hardware specs, and active runtimes",
                "description": (
                    "Query Google Colab subscription tier, eligible hardware accelerators "
                    "(GPU/TPU/CPU), sanitized active runtimes (proxy JWTs redacted), and local "
                    "slot uptime/kernel state."
                ),
                "inputSchema": {"type": "object", "properties": {}},
                "handler": self.handle_status,
            },
            "colab_ensure_runtime": {
                "title": "Create or reuse a stateful Colab runtime and Jupyter session",
                "description": (
                    "Provision or reuse an active Colab runtime and persistent Python kernel "
                    "session. Supports smart fallback aliases (auto, gpu_best, tpu_best, cpu_best) "
                    "or comma-separated priority lists (e.g. 'gpu_a100_highmem,gpu_a100,gpu_l4') "
                    "that automatically fall back on capacity/precondition rejections. "
                    f"Valid specs: {specs_text}."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "spec": {
                            "type": "string",
                            "description": (
                                "Hardware spec, alias (auto/gpu_best/tpu_best/cpu_best), or "
                                "comma-separated fallback list (default: auto)"
                            ),
                        },
                        "slot": {
                            "type": "string",
                            "description": "Named slot for parallel multi-runtime orchestration",
                        },
                        "new_session": {
                            "type": "boolean",
                            "description": "Start a fresh Python kernel session on the runtime",
                        },
                    },
                },
                "handler": self.handle_ensure_runtime,
            },
            "colab_exec": {
                "title": "Execute Python code in a stateful Colab session",
                "description": (
                    "Execute Python code inside an active Colab session, preserving in-memory "
                    "variables across calls when keep=true (default). Uses 240s stream windows "
                    "with automatic executionId continuation across transient proxy drops. "
                    "For long jobs (>10 min), prefer colab_job so the kernel stays responsive."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "code": {"type": "string", "description": "Python source code to execute"},
                        "spec": {
                            "type": "string",
                            "description": f"Hardware spec if creating a runtime ({specs_text})",
                        },
                        "slot": {
                            "type": "string",
                            "description": "Optional named machine slot",
                        },
                        "keep": {
                            "type": "boolean",
                            "description": "Keep runtime alive after execution (default: true)",
                        },
                        "max_continuations": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": MAX_CONTINUATIONS_LIMIT,
                            "description": "Max 4-minute continuation windows (default: 6)",
                        },
                    },
                    "required": ["code"],
                },
                "handler": self.handle_exec,
            },
            "colab_job": {
                "title": "Run and monitor detached background jobs on Colab",
                "description": (
                    "Manage detached background Python jobs under /tmp/colab-jobs/<job_id>/ "
                    "without blocking the main Jupyter kernel or risking HTTP proxy drop "
                    "interruptions. Actions: 'start' (launch inline code or local .py path), "
                    "'status' (non-blocking meta.json + log tail), 'logs' (non-blocking Range "
                    "tail), 'list' (non-blocking job listing), 'kill' (terminate process group)."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": ["start", "status", "logs", "list", "kill"],
                            "description": "Job lifecycle action",
                        },
                        "job_id": {
                            "type": "string",
                            "description": "Job identifier (auto-generated on start if omitted)",
                        },
                        "code": {
                            "type": "string",
                            "description": "Inline Python source code (for action='start')",
                        },
                        "path": {
                            "type": "string",
                            "description": "Local .py script path (for action='start')",
                        },
                        "args": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "CLI arguments for sys.argv (for action='start')",
                        },
                        "workdir": {
                            "type": "string",
                            "description": "Remote working directory (for action='start')",
                        },
                        "tail_bytes": {
                            "type": "integer",
                            "minimum": 0,
                            "maximum": jupyter.MAX_TAIL_BYTES,
                            "description": "Trailing or chunk log bytes to return on status/logs",
                        },
                        "offset": {
                            "type": "integer",
                            "minimum": 0,
                            "description": (
                                "Byte offset for incremental forward reading on action='logs' "
                                "(pass previous next_offset to stream new output)"
                            ),
                        },
                        "force": {
                            "type": "boolean",
                            "description": "Send SIGKILL instead of SIGTERM (for action='kill')",
                        },
                        "spec": {
                            "type": "string",
                            "description": "Hardware spec if creating a runtime on start",
                        },
                        "slot": {"type": "string", "description": "Optional named machine slot"},
                        "runtime": {"type": "string", "description": "Optional runtime name"},
                    },
                    "required": ["action"],
                },
                "handler": self.handle_job,
            },
            "colab_inspect": {
                "title": "Non-blocking inspection and kernel control on Colab",
                "description": (
                    "Inspect or rescue a running Colab runtime strictly via Jupyter REST APIs "
                    "without blocking on Python kernel execution (works even when the kernel is "
                    "busy). Actions: 'kernel' (idle/busy state), 'ls' (list remote directory), "
                    "'tail' (HTTP Range read from end or from byte 'offset'), 'interrupt' "
                    "(send KeyboardInterrupt to a busy kernel), 'restart' (restart kernel "
                    "without destroying the VM or /tmp)."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": ["kernel", "ls", "tail", "interrupt", "restart"],
                            "description": "Inspection or kernel control action (default: kernel)",
                        },
                        "remote_path": {
                            "type": "string",
                            "description": "Remote file or directory path (for ls/tail)",
                        },
                        "tail_bytes": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": jupyter.MAX_TAIL_BYTES,
                            "description": (
                                "Max bytes to read for action='tail' (default: 8192)"
                            ),
                        },
                        "offset": {
                            "type": "integer",
                            "minimum": 0,
                            "description": (
                                "Optional byte offset for forward incremental reading on "
                                "action='tail'"
                            ),
                        },
                        "kernel_id": {
                            "type": "string",
                            "description": (
                                "Optional Jupyter kernel ID for action='interrupt' or 'restart'"
                            ),
                        },
                        "slot": {"type": "string", "description": "Optional named machine slot"},
                        "runtime": {"type": "string", "description": "Optional runtime name"},
                    },
                },
                "handler": self.handle_inspect,
            },
            "colab_run_script": {
                "title": "Run a local Python script on Colab",
                "description": (
                    "Read a local .py file, execute it as __main__ inside the Colab runtime, "
                    "and remove the temporary script on exit."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Local path to .py script"},
                        "args": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "CLI arguments for sys.argv",
                        },
                        "spec": {"type": "string", "description": "Hardware spec (default: auto)"},
                        "slot": {"type": "string", "description": "Optional named machine slot"},
                        "keep": {
                            "type": "boolean",
                            "description": "Keep runtime alive afterwards (default: true)",
                        },
                        "max_continuations": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": MAX_CONTINUATIONS_LIMIT,
                            "description": "Max 4-minute continuation windows (default: 6)",
                        },
                    },
                    "required": ["path"],
                },
                "handler": self.handle_run_script,
            },
            "colab_upload": {
                "title": "Upload a local file or directory to Colab",
                "description": (
                    "Upload binary/archive files (or directories with recursive=true) directly to "
                    "Colab via Jupyter connectionInfo (4 MiB chunked transfer, non-blocking)."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "local_path": {
                            "type": "string",
                            "description": "Local source file or directory path",
                        },
                        "remote_path": {
                            "type": "string",
                            "description": "Remote destination (relative paths anchor at /content)",
                        },
                        "recursive": {
                            "type": "boolean",
                            "description": "Upload a local directory recursively (default: false)",
                        },
                        "exclude": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": (
                                "Optional glob/name patterns to skip on recursive upload "
                                "(defaults to .git, __pycache__, .venv, node_modules, *.pyc; "
                                "pass [] to disable)"
                            ),
                        },
                        "runtime": {"type": "string", "description": "Optional runtime name"},
                        "slot": {"type": "string", "description": "Optional named machine slot"},
                    },
                    "required": ["local_path", "remote_path"],
                },
                "handler": self.handle_upload,
            },
            "colab_download": {
                "title": "Download a file or directory from Colab to local disk",
                "description": (
                    "Stream-download files (or directories with recursive=true) from Colab via "
                    "Jupyter connectionInfo with atomic staging (non-blocking)."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "remote_path": {
                            "type": "string",
                            "description": "Remote source path (relative paths anchor at /content)",
                        },
                        "local_path": {
                            "type": "string",
                            "description": "Local destination file or directory path",
                        },
                        "recursive": {
                            "type": "boolean",
                            "description": (
                                "Download a remote directory recursively (default: false)"
                            ),
                        },
                        "runtime": {"type": "string", "description": "Optional runtime name"},
                        "slot": {"type": "string", "description": "Optional named machine slot"},
                    },
                    "required": ["remote_path", "local_path"],
                },
                "handler": self.handle_download,
            },
            "colab_bootstrap_drive": {
                "title": "Install SHA256-verified rclone on Colab with ephemeral Drive access",
                "description": (
                    "Install rclone inside the Colab runtime and write ONLY a short-lived (~1h) "
                    "OAuth access_token minted from local rclone into RAM-only /dev/shm (0600). "
                    "Automatically force-mints a fresh ~60m token when the local cached token has "
                    "less than min_ttl_seconds (default: 2400s) remaining, and returns "
                    "token_expiry + ttl_seconds. Pass verify_quota=false for fast mid-job hot "
                    "refreshes. No refresh_token ever leaves localhost."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "remote": {
                            "type": "string",
                            "description": "Local rclone remote name (default: gdrive)",
                        },
                        "min_ttl_seconds": {
                            "type": "integer",
                            "minimum": 0,
                            "description": (
                                "Minimum remaining token lifetime in seconds before forcing a "
                                "fresh OAuth mint locally (default: 2400)"
                            ),
                        },
                        "force_refresh": {
                            "type": "boolean",
                            "description": (
                                "Always mint a fresh ~60m access_token locally even if the cached "
                                "token is still valid (default: false)"
                            ),
                        },
                        "verify_quota": {
                            "type": "boolean",
                            "description": (
                                "Run remote `rclone about` on Colab to verify Drive quota "
                                "(default: true; set false for fast ~2s mid-job hot-refresh)"
                            ),
                        },
                        "spec": {
                            "type": "string",
                            "description": "Hardware spec if creating a runtime (default: auto)",
                        },
                        "slot": {"type": "string", "description": "Optional named machine slot"},
                    },
                },
                "handler": self.handle_bootstrap_drive,
            },
            "colab_inject_secret": {
                "title": "Inject an operator-allowlisted secret into Colab session RAM",
                "description": (
                    "Resolve an explicitly allowlisted secret (via COLAB_MCP_SECRET_MAP or "
                    "COLAB_MCP_ALLOWED_ENV) locally and set it as an environment variable in the "
                    "Colab kernel RAM without exposing its value in prompts, logs, or remote disk."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "name": {
                            "type": "string",
                            "description": "Allowlisted environment variable name to inject",
                        },
                        "spec": {
                            "type": "string",
                            "description": "Hardware spec if creating a runtime (default: auto)",
                        },
                        "slot": {"type": "string", "description": "Optional named machine slot"},
                    },
                    "required": ["name"],
                },
                "handler": self.handle_inject_secret,
            },
            "colab_list": {
                "title": "List active Colab runtimes",
                "description": (
                    "List sanitized active Colab runtimes (proxy JWTs redacted) alongside "
                    "managed local slots with uptime, idle duration, stale status, and "
                    "non-blocking kernel state."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "prune_stale": {
                            "type": "boolean",
                            "description": (
                                "Remove dead/reclaimed local slots not present in active "
                                "runtimes (default: false)"
                            ),
                        },
                    },
                },
                "handler": self.handle_list,
            },
            "colab_delete": {
                "title": "Delete a Colab runtime and stop billing compute units",
                "description": (
                    "Destroy the specified (or currently managed) Colab runtime immediately."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "runtime": {
                            "type": "string",
                            "description": "Optional runtime name; defaults to managed slot",
                        },
                        "slot": {
                            "type": "string",
                            "description": "Optional named machine slot to delete",
                        },
                    },
                },
                "handler": self.handle_delete,
            },
        }


ToolHandler = Callable[[dict[str, Any]], dict[str, Any]]
