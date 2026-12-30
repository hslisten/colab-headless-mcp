"""Core orchestration service implementing every MCP tool and CLI operation."""

from __future__ import annotations

import base64
import concurrent.futures
import contextlib
import http.client
import json
import os
import random
import secrets as py_secrets
import threading
import time
import urllib.error
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from colab_headless_mcp import daemon, drive, jobs, jupyter, secrets
from colab_headless_mcp.auth import TokenManager
from colab_headless_mcp.client import ColabUpstreamClient
from colab_headless_mcp.config import (
    EXEC_STREAM_TIMEOUT_S,
    MAX_CONTINUATIONS_LIMIT,
    RUNTIME_RE,
    SESSION_RE,
    SPECS,
    RequestCancelledError,
    Settings,
    current_call_context,
    parse_spec_candidates,
    redact_secrets,
    redact_value,
)
from colab_headless_mcp.lifecycle import (
    MAX_DRIVE_AUTO_REFRESH_MINUTES,
    MAX_KEEPALIVE_MINUTES,
    MIN_DRIVE_AUTO_REFRESH_MINUTES,
    SlotLifecycleManager,
    validate_delete_policy,
)
from colab_headless_mcp.schemas import MAX_WAIT_TIMEOUT_S, build_tool_registry
from colab_headless_mcp.state import (
    StateStore,
    describe_persisted_lifecycle,
    rename_slot,
    resolve_runtime_name,
    resolve_slot_key,
)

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

_RATE_LIMIT_MARKERS: tuple[str, ...] = (
    "http 429",
    "quota exceeded for quota metric",
    "resource_exhausted",
)
# Google enforces execute calls per minute per user; these waits outlast that window.
RATE_LIMIT_DELAYS_S: tuple[float, ...] = (5.0, 10.0, 20.0, 40.0, 60.0, 60.0, 60.0)

HOLD_START_WINDOW_S = 15
HOLD_CONFIRM_TIMEOUT_S = 60.0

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


def _is_rate_limit_error(message: str) -> bool:
    lowered = message.lower()
    return any(marker in lowered for marker in _RATE_LIMIT_MARKERS)


def _is_free_tier(tier: str) -> bool:
    normalized = tier.strip().upper()
    return normalized in {"FREE", "NONE"} or normalized.endswith(("_FREE", "_NONE"))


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


def _build_script_wrapper(script_path: Path, script_args: list[str]) -> str:
    source = script_path.read_text(encoding="utf-8")
    b64_source = base64.b64encode(source.encode("utf-8")).decode("ascii")
    return (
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


def _build_command_wrapper(command: str | list[str], workdir: str | None = None) -> str:
    cwd_val = str(workdir).strip() if workdir else None
    if isinstance(command, str):
        cleaned = command.strip()
        if not cleaned:
            raise ValueError("'command' must be non-empty")
        argv_expr = (
            f"(['/bin/bash', '-lc', {cleaned!r}] if os.path.exists('/bin/bash') "
            f"else ['/bin/sh', '-c', {cleaned!r}])"
        )
    else:
        argv_list = [str(part) for part in command]
        if not argv_list or not argv_list[0].strip():
            raise ValueError("'command' argv list must be non-empty")
        argv_expr = repr(argv_list)
    return (
        "import os, subprocess, sys, threading\n"
        f"_argv = {argv_expr}\n"
        f"_proc = subprocess.Popen(\n"
        f"    _argv, cwd={cwd_val!r}, stdout=subprocess.PIPE, stderr=subprocess.PIPE,\n"
        "    text=True, bufsize=1\n"
        ")\n"
        "def _pump(_src, _dst):\n"
        "    try:\n"
        "        for _line in _src:\n"
        "            _dst.write(_line)\n"
        "            _dst.flush()\n"
        "    finally:\n"
        "        _src.close()\n"
        "_t_out = threading.Thread(target=_pump, args=(_proc.stdout, sys.stdout), daemon=True)\n"
        "_t_err = threading.Thread(target=_pump, args=(_proc.stderr, sys.stderr), daemon=True)\n"
        "_t_out.start()\n"
        "_t_err.start()\n"
        "_rc = _proc.wait()\n"
        "_t_out.join(timeout=2.0)\n"
        "_t_err.join(timeout=2.0)\n"
        "if _rc != 0:\n"
        "    raise RuntimeError(f'Command exited with code {_rc}')\n"
    )


class ColabService:
    """Stateful orchestrator implementing every MCP tool and CLI operation."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        tokens: TokenManager | None = None,
        client: ColabUpstreamClient | None = None,
        state: StateStore | None = None,
        lifecycle: SlotLifecycleManager | None = None,
        daemon_mode: bool | None = None,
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
        self.lifecycle = SlotLifecycleManager() if lifecycle is None else lifecycle
        if daemon_mode is not None:
            self._daemon_mode = bool(daemon_mode)
        elif client is not None:
            self._daemon_mode = False
        else:
            env_mode = os.environ.get("COLAB_MCP_DAEMON_MODE", "daemon").strip().lower()
            self._daemon_mode = env_mode != "inprocess"
        self._slot_locks_guard = threading.Lock()
        self._slot_locks: dict[str, threading.RLock] = {}

    def close(self) -> None:
        """Shut down in-process lifecycle threads (leaves detached cross-session daemon alive)."""
        self.lifecycle.close()

    def _require_explicit_target(
        self,
        args: dict[str, Any],
        *,
        action_name: str,
        allow_runtime: bool = True,
    ) -> None:
        if not self.settings.require_slot:
            return
        has_slot = bool(str(args.get("slot") or "").strip())
        has_runtime = allow_runtime and bool(str(args.get("runtime") or "").strip())
        if has_slot or has_runtime:
            return
        suffix = " or 'runtime'" if allow_runtime else ""
        raise ValueError(
            f"COLAB_MCP_REQUIRE_SLOT is enabled: {action_name} requires an explicit 'slot'"
            f"{suffix} to prevent mutating the shared default_slot."
        )

    def _refuse_paid_runtime(self) -> None:
        """Raise unless the account is on the free tier (fail closed if tier cannot be read)."""
        res = self.client.call_tool("get_subscription", {}, timeout_s=60)
        tier = ""
        if not res["is_error"]:
            structured = res.get("structured")
            tier = str(
                structured.get("tier") or ""
                if isinstance(structured, dict)
                else res.get("text", "")
            )
            if _is_free_tier(tier):
                return
        raise PermissionError(
            f"COLAB_MCP_REQUIRE_PAID_OK is enabled and this account has tier {tier or '?'}: "
            "creating a new runtime uses compute units. Nothing was created. Ask the user "
            "first, then call ensure_runtime with paid_ok=true (CLI: ensure --paid-ok)."
        )

    def _mutate_slot_lifecycle(
        self,
        slot_key: str,
        mutator: Callable[[dict[str, Any]], None],
    ) -> None:
        def _apply(current: dict[str, Any]) -> None:
            slots = current.get("slots") or {}
            entry = slots.get(slot_key)
            if not isinstance(entry, dict):
                return
            lc = entry.setdefault("lifecycle", {})
            if not isinstance(lc, dict):
                lc = {}
                entry["lifecycle"] = lc
            mutator(lc)
            if not lc:
                entry.pop("lifecycle", None)

        self.state.update(_apply)

    def _merged_slot_lifecycle(self, slot_name: str, entry: dict[str, Any]) -> dict[str, Any]:
        merged = describe_persisted_lifecycle(entry)
        live = self.lifecycle.describe_slot(slot_name)
        if live:
            merged.update(live)
        return merged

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

    def _main_kernel_busy(self, runtime_name: str) -> bool:
        """True when a non-`hold_kernel` kernel is currently busy."""
        if self._probe_kernel_state(runtime_name) != "busy":
            return False
        try:
            held = jupyter.held_kernel_ids(self.client, runtime_name)
            kernels = jupyter.list_kernels(self.client, runtime_name, timeout_s=5)
        except Exception:
            return True
        return any(k["execution_state"] == "busy" and k["id"] not in held for k in kernels)

    def _probe_main_kernel_state(self, runtime_name: str) -> str:
        """Like `_probe_kernel_state`, but ignores busy `hold_kernel` sessions."""
        state = self._probe_kernel_state(runtime_name)
        if state == "busy" and not self._main_kernel_busy(runtime_name):
            return "idle"
        return state

    def _ping_session_noop(self, session_name: str) -> None:
        self.execute_in_session(session_name, "pass", max_continuations=1, stream_timeout_s=30)

    def _delete_runtime_internal(self, slot_hint: str | None, runtime_name: str) -> dict[str, Any]:
        with self._slot_lock(slot_hint or runtime_name):
            self.lifecycle.cancel_runtime(runtime_name)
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

    def _background_drive_refresh(
        self,
        slot_key: str,
        runtime_name: str,
        session_name: str,
        min_ttl_seconds: int,
    ) -> dict[str, Any]:
        tok = drive.mint_ephemeral_drive_token(
            self.settings.drive_token_file,
            min_ttl_seconds=min_ttl_seconds,
            force_refresh=True,
        )
        with self._slot_lock(slot_key):
            if self._main_kernel_busy(runtime_name):
                raise RuntimeError("Kernel busy during Drive token refresh")
            code = drive.build_drive_connect_code(
                tok,
                deploy_client=False,
                verify_quota=False,
            )
            exec_res = self.execute_in_session(
                session_name,
                code,
                max_continuations=1,
                redact_values=(tok.access_token, tok.ram_payload_json),
                stream_timeout_s=60,
            )
        if not exec_res["ok"]:
            raise RuntimeError("Background Drive token hot-refresh failed")
        return {"token_expiry": tok.expiry, "ttl_seconds": tok.ttl_seconds}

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
        to_probe: list[tuple[str, str]] = []
        for slot_name, entry in raw_slots.items():
            if not isinstance(entry, dict):
                continue
            item = dict(entry)
            item.pop("lifecycle", None)
            created_at = item.get("created_at")
            if isinstance(created_at, (int, float)):
                item["uptime_minutes"] = round(max(0.0, (now - float(created_at)) / 60.0), 1)
            updated_at = item.get("updated_at")
            if isinstance(updated_at, (int, float)):
                item["idle_minutes"] = round(max(0.0, (now - float(updated_at)) / 60.0), 1)
            rt_name = str(item.get("runtime", ""))
            is_stale = (
                active_runtime_names is not None
                and bool(rt_name)
                and (rt_name not in active_runtime_names)
            )
            if active_runtime_names is not None:
                item["stale"] = is_stale
            if is_stale:
                item["kernel_state"] = "terminated"
            elif include_kernel_state and rt_name:
                to_probe.append((slot_name, rt_name))
            lifecycle_info = self._merged_slot_lifecycle(slot_name, entry)
            if lifecycle_info:
                item.update(lifecycle_info)
            enriched_slots[slot_name] = item

        if len(to_probe) == 1:
            slot_name, rt_name = to_probe[0]
            enriched_slots[slot_name]["kernel_state"] = self._probe_kernel_state(rt_name)
        elif len(to_probe) > 1:
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=min(8, len(to_probe)),
                thread_name_prefix="colab-probe",
            ) as pool:
                future_map = {
                    pool.submit(self._probe_kernel_state, rt_name): slot_name
                    for slot_name, rt_name in to_probe
                }
                for fut, slot_name in future_map.items():
                    enriched_slots[slot_name]["kernel_state"] = fut.result()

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
            raise RuntimeError(
                f"create_session on {runtime_name} failed: {redact_secrets(ses_res['text'][:300])}"
            )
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
        wait_timeout_seconds: int = 0,
        retry_interval_seconds: int = 20,
        keepalive_minutes: int | None = None,
        auto_delete_on_expire: bool = False,
        paid_ok: bool = False,
    ) -> dict[str, Any]:
        wait_s = int(wait_timeout_seconds)
        if wait_s < 0 or wait_s > MAX_WAIT_TIMEOUT_S:
            raise ValueError(
                f"wait_timeout_seconds must be between 0 and {MAX_WAIT_TIMEOUT_S}, got {wait_s}"
            )
        retry_s = int(retry_interval_seconds)
        if retry_s < 1 or retry_s > 120:
            raise ValueError(f"retry_interval_seconds must be between 1 and 120, got {retry_s}")

        requested_candidates, is_alias = parse_spec_candidates(spec)
        lock_key = self._resolve_lock_key(slot, spec)
        with self._slot_lock(lock_key):
            result = self._ensure_runtime_and_session_locked(
                spec=spec,
                new_session=new_session,
                slot=slot,
                requested_candidates=requested_candidates,
                is_alias=is_alias,
                wait_timeout_seconds=wait_s,
                retry_interval_seconds=retry_s,
                paid_ok=paid_ok,
            )
            if keepalive_minutes is not None:
                mins = int(keepalive_minutes)
                if mins < 0 or mins > MAX_KEEPALIVE_MINUTES:
                    raise ValueError(
                        f"keepalive_minutes must be between 0 and {MAX_KEEPALIVE_MINUTES}, "
                        f"got {mins}"
                    )
                slot_name = result["slot"]
                if mins == 0:
                    self._mutate_slot_lifecycle(slot_name, lambda lc: lc.pop("keepalive", None))
                    self.lifecycle.cancel_keepalive(slot_name)
                    result["keepalive"] = {"enabled": False, "keepalive_minutes": 0}
                else:
                    deadline_epoch = time.time() + (float(mins) * 60.0)
                    auto_del = bool(auto_delete_on_expire)

                    def _save_ka(
                        lc: dict[str, Any],
                        _mins: int = mins,
                        _dl: float = deadline_epoch,
                        _ad: bool = auto_del,
                    ) -> None:
                        lc["keepalive"] = {
                            "minutes": _mins,
                            "deadline_epoch": _dl,
                            "auto_delete_on_expire": _ad,
                            "pings": 0,
                            "skipped_busy": 0,
                            "last_ping_at": None,
                            "last_error": "",
                        }

                    self._mutate_slot_lifecycle(slot_name, _save_ka)
                    if self._daemon_mode:
                        daemon_info = daemon.ensure_daemon_running(self.settings)
                        result["keepalive"] = {
                            "enabled": True,
                            "keepalive_minutes": mins,
                            "keepalive_until": round(deadline_epoch, 1),
                            "auto_delete_on_expire": auto_del,
                            "persistent": True,
                            "daemon": daemon_info,
                        }
                    else:
                        ka = self.lifecycle.set_keepalive(
                            slot_name,
                            result["runtime"],
                            result["session"],
                            mins,
                            auto_delete_on_expire=auto_del,
                            probe_kernel_state=self._probe_kernel_state,
                            ping_fn=self._ping_session_noop,
                            delete_fn=lambda s, rt: self._delete_runtime_internal(s, rt),
                        )
                        result["keepalive"] = ka
            return result

    def _ensure_runtime_and_session_locked(
        self,
        *,
        spec: str,
        new_session: bool,
        slot: str | None,
        requested_candidates: tuple[str, ...],
        is_alias: bool,
        wait_timeout_seconds: int,
        retry_interval_seconds: int,
        paid_ok: bool,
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
                    f"Failed to create session on {cached_rt}: "
                    f"{redact_secrets(ses_res['text'][:300])}"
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
            self.lifecycle.update_session(slot_key, session_name)
            return {
                "ok": True,
                "slot": slot_key,
                "runtime": cached_rt,
                "session": session_name,
                "spec": cached_spec,
                "reused_runtime": True,
                "reused_session": False,
            }

        if self.settings.require_paid_ok and not paid_ok:
            self._refuse_paid_runtime()
        candidates = self._resolve_candidate_specs(spec)
        wait_started = time.monotonic()
        wait_deadline = wait_started + float(wait_timeout_seconds)
        wait_rounds = 0
        fallback_attempts: list[dict[str, str]] = []
        chosen_spec: str | None = None
        runtime_name: str | None = None

        ctx = current_call_context()
        while True:
            if ctx.cancel_event is not None and ctx.cancel_event.is_set():
                raise RequestCancelledError("ensure_runtime wait polling cancelled by client")
            wait_rounds += 1
            if ctx.progress_cb is not None and wait_timeout_seconds > 0:
                elapsed = round(time.monotonic() - wait_started, 1)
                ctx.progress_cb(
                    min(elapsed, float(wait_timeout_seconds)),
                    float(wait_timeout_seconds),
                    f"Polling capacity for {spec} (round {wait_rounds})...",
                )
            round_attempts: list[dict[str, str]] = []
            round_retryable = False
            for index, cand in enumerate(candidates):
                if ctx.cancel_event is not None and ctx.cancel_event.is_set():
                    raise RequestCancelledError("ensure_runtime wait polling cancelled by client")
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

                round_attempts.append({"spec": cand, "error": err_detail})
                if _is_retryable_spec_error(err_detail):
                    round_retryable = True
                has_more = index + 1 < len(candidates)
                if not has_more:
                    break
                if len(candidates) > 1 and _is_retryable_spec_error(err_detail):
                    continue
                if not is_alias and len(candidates) > 1:
                    continue
                break

            fallback_attempts = round_attempts
            if runtime_name:
                break
            remaining = wait_deadline - time.monotonic()
            if wait_timeout_seconds <= 0 or remaining <= 0 or not round_retryable:
                break
            jitter = random.uniform(0.85, 1.15)
            sleep_s = min(remaining, float(retry_interval_seconds) * jitter)
            ctx.sleep(sleep_s, "ensure_runtime wait polling")

        if not runtime_name or not chosen_spec:
            waited_note = (
                f" after {wait_rounds} rounds ({time.monotonic() - wait_started:.1f}s)"
                if wait_rounds > 1
                else ""
            )
            if len(fallback_attempts) == 1:
                only = fallback_attempts[0]
                raise RuntimeError(
                    f"create_runtime ({only['spec']}) failed{waited_note}: {only['error']}"
                )
            summary = "; ".join(f"{a['spec']}: {a['error']}" for a in fallback_attempts)
            raise RuntimeError(f"create_runtime failed for all candidates{waited_note} ({summary})")

        ses_res = self.client.call_tool("create_session", {"parent": runtime_name}, timeout_s=120)
        session_name = _extract_session(ses_res)
        if not session_name:
            raise RuntimeError(
                f"create_session on {runtime_name} failed: {redact_secrets(ses_res['text'][:400])}"
            )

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
        if wait_rounds > 1:
            result["wait_attempts"] = wait_rounds
            result["waited_seconds"] = round(time.monotonic() - wait_started, 1)
        return result

    def _call_execute_code(self, arguments: dict[str, Any], *, timeout_s: int) -> dict[str, Any]:
        """Call `execute_code`; wait and retry on Google's per-minute rate limit.

        A rate-limited call (HTTP 429 / RESOURCE_EXHAUSTED) never starts its code, so
        retrying with the same `executionId` is safe and consumes no continuation window.
        """
        ctx = current_call_context()
        waited = 0.0
        for delay in RATE_LIMIT_DELAYS_S:
            try:
                res = self.client.call_tool("execute_code", arguments, timeout_s=timeout_s)
            except RuntimeError as exc:
                if not _is_rate_limit_error(str(exc)):
                    raise
            else:
                if not (res["is_error"] and _is_rate_limit_error(res.get("text", ""))):
                    return res
            sleep_s = delay * random.uniform(0.9, 1.1) if delay > 0 else 0.0
            waited += sleep_s
            if ctx.progress_cb is not None:
                ctx.progress_cb(
                    waited, None, f"Execute rate limit reached; next try in {sleep_s:.1f}s"
                )
            ctx.sleep(sleep_s, "execute_code rate-limit wait")
        return self.client.call_tool("execute_code", arguments, timeout_s=timeout_s)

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
                res = self._call_execute_code(
                    {"session": session_name, "executionId": execution_id, "code": code},
                    timeout_s=stream_timeout_s,
                )
            except RequestCancelledError:
                raise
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
                "result": redact_value(structured.get("result"), redact_values),
                "error": exec_error,
                "truncated": bool(structured.get("outputTruncated")),
                "continuations": attempt,
            }

        raise RuntimeError(f"execute_code exceeded {continuations} continuation windows")

    # ------------------------------------------------------------------
    # Tool handlers
    # ------------------------------------------------------------------

    def handle_status(self, _args: dict[str, Any]) -> dict[str, Any]:
        init_fn = getattr(self.client, "ensure_initialized", None)
        if callable(init_fn):
            init_fn()
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=3,
            thread_name_prefix="colab-status",
        ) as pool:
            f_sub = pool.submit(self.client.call_tool, "get_subscription", {}, timeout_s=60)
            f_specs = pool.submit(self.client.call_tool, "list_runtime_specs", {}, timeout_s=60)
            f_rts = pool.submit(self.client.call_tool, "list_runtimes", {}, timeout_s=60)
            sub = f_sub.result()
            specs = f_specs.result()
            runtimes = f_rts.result()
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
            "daemon": daemon.get_daemon_status(self.settings),
        }

    def _rename_managed_slot(
        self,
        slot: str | None,
        rename_to: str,
        *,
        swap: bool = False,
    ) -> dict[str, Any]:
        reg = self.state.load()
        src_slot = (
            str(slot).strip() if slot and str(slot).strip() else str(reg.get("default_slot") or "")
        )
        dst_slot = rename_to.strip()
        if not src_slot:
            raise RuntimeError("No active default slot to rename; pass 'slot' explicitly.")
        first_lock, second_lock = sorted((src_slot, dst_slot))
        with self._slot_lock(first_lock), self._slot_lock(second_lock):
            moved = rename_slot(self.state, src_slot, dst_slot, swap=swap)
            self.lifecycle.rename_slot(src_slot, dst_slot, swap=bool(moved["swapped"]))
        entry = moved["entry"]
        out: dict[str, Any] = {
            "ok": True,
            "old_slot": moved["old_slot"],
            "slot": moved["slot"],
            "swapped": moved["swapped"],
            "runtime": entry.get("runtime"),
            "session": entry.get("session"),
            "spec": entry.get("spec"),
        }
        if moved["swapped"] and isinstance(moved.get("other_entry"), dict):
            other = moved["other_entry"]
            out["swapped_with"] = {
                "slot": moved["old_slot"],
                "runtime": other.get("runtime"),
                "session": other.get("session"),
                "spec": other.get("spec"),
            }
        return out

    def handle_ensure_runtime(self, args: dict[str, Any]) -> dict[str, Any]:
        self._require_explicit_target(args, action_name="ensure_runtime", allow_runtime=False)
        rename_to_raw = args.get("rename_to")
        if rename_to_raw is not None and str(rename_to_raw).strip():
            slot = args.get("slot")
            return self._rename_managed_slot(
                str(slot) if slot else None,
                str(rename_to_raw),
                swap=bool(args.get("swap", False)),
            )
        spec = str(args.get("spec", "auto")).strip() or "auto"
        new_session = bool(args.get("new_session", False))
        slot = args.get("slot")
        wait_timeout = int(args.get("wait_timeout_seconds", 0) or 0)
        retry_interval = int(args.get("retry_interval_seconds", 20) or 20)
        keepalive_raw = args.get("keepalive_minutes")
        keepalive_minutes = None if keepalive_raw is None else int(keepalive_raw)
        auto_delete = bool(args.get("auto_delete_on_expire", False))
        return self.ensure_runtime_and_session(
            spec=spec,
            new_session=new_session,
            slot=str(slot) if slot else None,
            wait_timeout_seconds=wait_timeout,
            retry_interval_seconds=retry_interval,
            keepalive_minutes=keepalive_minutes,
            auto_delete_on_expire=auto_delete,
            paid_ok=bool(args.get("paid_ok", False)),
        )

    def handle_exec(self, args: dict[str, Any]) -> dict[str, Any]:
        self._require_explicit_target(args, action_name="exec", allow_runtime=False)
        raw_code = str(args.get("code", "") or "")
        path_arg = args.get("path")
        command_arg = args.get("command")
        provided = sum(
            [
                bool(raw_code.strip()),
                bool(path_arg and str(path_arg).strip()),
                bool(command_arg)
                if not isinstance(command_arg, str)
                else bool(command_arg.strip()),
            ]
        )
        if provided != 1:
            raise ValueError("Provide exactly one of non-empty 'code', 'path', or 'command'")

        if path_arg and str(path_arg).strip():
            script_path = Path(str(path_arg)).expanduser().resolve()
            if not script_path.is_file():
                raise FileNotFoundError(f"Script not found: {script_path}")
            script_args = [str(x) for x in (args.get("args") or [])]
            code = _build_script_wrapper(script_path, script_args)
        elif command_arg is not None and (
            (isinstance(command_arg, str) and command_arg.strip())
            or (isinstance(command_arg, list) and len(command_arg) > 0)
        ):
            workdir = str(args["workdir"]) if args.get("workdir") else None
            code = _build_command_wrapper(command_arg, workdir=workdir)
        else:
            code = raw_code

        spec = str(args.get("spec", "auto")).strip() or "auto"
        slot = args.get("slot")
        slot_str = str(slot) if slot else None
        keep = bool(args.get("keep", True))
        max_continuations = _validate_continuations(args.get("max_continuations", 6))

        with self._slot_lock(self._resolve_lock_key(slot_str, spec)):
            ensured = self.ensure_runtime_and_session(
                spec=spec,
                new_session=False,
                slot=slot_str,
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
                self._delete_runtime_internal(slot_key, runtime_name)
            return exec_res

    def handle_upload(self, args: dict[str, Any]) -> dict[str, Any]:
        self._require_explicit_target(args, action_name="upload", allow_runtime=True)
        slot = args.get("slot")
        slot_str = str(slot) if slot else None
        runtime_name = resolve_runtime_name(self.state, args.get("runtime"), slot_str)
        local_path = str(args["local_path"])
        remote_path = str(args["remote_path"])
        recursive = bool(args.get("recursive", False))
        pack = bool(args.get("pack", False))
        concurrency = int(args.get("concurrency", 4) or 4)
        raw_exclude = args.get("exclude")
        exclude = [str(p) for p in raw_exclude] if raw_exclude is not None else None
        use_default_raw = args.get("use_default_excludes")
        use_defaults = None if use_default_raw is None else bool(use_default_raw)
        ctx = current_call_context()
        src = Path(local_path).expanduser().resolve()
        if src.is_dir():
            if pack:
                return self._upload_directory_packed(
                    runtime_name,
                    local_path,
                    remote_path,
                    slot=slot_str,
                    exclude=exclude,
                    use_default_excludes=use_defaults,
                )
            if not recursive:
                raise ValueError(
                    f"{src} is a directory; pass recursive=true (or pack=true) to upload"
                )
            up_kwargs: dict[str, Any] = {"exclude": exclude, "concurrency": concurrency}
            if use_defaults is not None:
                up_kwargs["use_default_excludes"] = use_defaults
            if ctx.progress_cb is not None:
                up_kwargs["progress_cb"] = ctx.progress_cb
            if ctx.cancel_event is not None:
                up_kwargs["cancel_event"] = ctx.cancel_event
            return jupyter.upload_directory(
                self.client,
                runtime_name,
                local_path,
                remote_path,
                **up_kwargs,
            )
        file_kwargs: dict[str, Any] = {}
        if ctx.progress_cb is not None:
            file_kwargs["progress_cb"] = ctx.progress_cb
        if ctx.cancel_event is not None:
            file_kwargs["cancel_event"] = ctx.cancel_event
        return jupyter.upload_file(
            self.client, runtime_name, local_path, remote_path, **file_kwargs
        )

    def _upload_directory_packed(
        self,
        runtime_name: str,
        local_path: str,
        remote_path: str,
        *,
        slot: str | None,
        exclude: list[str] | None,
        use_default_excludes: bool | None = None,
    ) -> dict[str, Any]:
        pack_kwargs: dict[str, Any] = {"exclude": exclude}
        if use_default_excludes is not None:
            pack_kwargs["use_default_excludes"] = use_default_excludes
        archive_path, files_count, skipped_count, raw_bytes = jupyter.pack_directory_tar_gz(
            local_path, **pack_kwargs
        )
        remote_tar = f"/tmp/.colab_pack_{py_secrets.token_hex(6)}.tar.gz"
        try:
            archive_bytes = archive_path.stat().st_size
            jupyter.upload_file(self.client, runtime_name, str(archive_path), remote_tar)
        finally:
            archive_path.unlink(missing_ok=True)

        with self._slot_lock(slot or runtime_name):
            if self._main_kernel_busy(runtime_name):
                raise RuntimeError(
                    f"Main Jupyter kernel on {runtime_name} is currently busy; cannot unpack "
                    "tar archive. Use pack=false for non-blocking REST directory upload."
                )
            session_name = self._resolve_session_for_runtime(runtime_name, slot=slot)
            unpack_code = jupyter.build_unpack_tar_code(remote_tar, remote_path)
            exec_res = self.execute_in_session(session_name, unpack_code, max_continuations=1)
        if not exec_res["ok"]:
            detail = exec_res["stderr"] or exec_res["error"] or "tar unpack failed"
            raise RuntimeError(f"Failed to unpack packed upload on {runtime_name}: {detail}")
        rel_dest = jupyter.normalize_remote_path(remote_path)
        return {
            "ok": True,
            "via": "tar.gz",
            "remote_path": f"/{rel_dest}",
            "files": files_count,
            "skipped": skipped_count,
            "bytes": raw_bytes,
            "archive_bytes": archive_bytes,
        }

    def _download_directory_packed(
        self,
        runtime_name: str,
        remote_path: str,
        local_path: str,
        *,
        slot: str | None,
    ) -> dict[str, Any]:
        import tempfile

        remote_tar = f"/tmp/.colab_dlpack_{py_secrets.token_hex(6)}.tar.gz"
        with self._slot_lock(slot or runtime_name):
            if self._main_kernel_busy(runtime_name):
                raise RuntimeError(
                    f"Main Jupyter kernel on {runtime_name} is currently busy; cannot pack "
                    "directory on Colab. Use pack=false for non-blocking REST download."
                )
            session_name = self._resolve_session_for_runtime(runtime_name, slot=slot)
            pack_code = jupyter.build_pack_tar_code(remote_path, remote_tar)
            exec_res = self.execute_in_session(session_name, pack_code, max_continuations=1)
        if not exec_res["ok"]:
            detail = exec_res["stderr"] or exec_res["error"] or "tar pack failed"
            raise RuntimeError(f"Failed to pack remote path on {runtime_name}: {detail}")
        meta: dict[str, Any] = {}
        with contextlib.suppress(json.JSONDecodeError):
            meta = json.loads(exec_res["stdout"].strip())

        fd, tmp_name = tempfile.mkstemp(prefix="colab-dlpack-", suffix=".tar.gz")
        os.close(fd)
        local_tar = Path(tmp_name)
        try:
            jupyter.download_file(self.client, runtime_name, remote_tar, str(local_tar))
            archive_bytes = int(meta.get("archive_bytes") or local_tar.stat().st_size)
            files_count = jupyter.unpack_tar_gz_safe(local_tar, Path(local_path).expanduser())
        finally:
            local_tar.unlink(missing_ok=True)
            with contextlib.suppress(Exception):
                jupyter.delete_remote_file(self.client, runtime_name, remote_tar)

        rel_src = jupyter.normalize_remote_path(remote_path)
        return {
            "ok": True,
            "via": "tar.gz",
            "remote_path": f"/{rel_src}",
            "local_path": str(Path(local_path).expanduser().resolve()),
            "files": int(meta.get("files", files_count)),
            "bytes": int(meta.get("raw_bytes", archive_bytes)),
            "archive_bytes": archive_bytes,
        }

    def handle_download(self, args: dict[str, Any]) -> dict[str, Any]:
        self._require_explicit_target(args, action_name="download", allow_runtime=True)
        slot = args.get("slot")
        slot_str = str(slot) if slot else None
        runtime_name = resolve_runtime_name(self.state, args.get("runtime"), slot_str)
        remote_path = str(args["remote_path"])
        local_path = str(args["local_path"])
        concurrency = int(args.get("concurrency", 4) or 4)
        ctx = current_call_context()
        if bool(args.get("pack", False)):
            return self._download_directory_packed(
                runtime_name,
                remote_path,
                local_path,
                slot=slot_str,
            )
        if bool(args.get("recursive", False)):
            dl_kwargs: dict[str, Any] = {"concurrency": concurrency}
            if ctx.progress_cb is not None:
                dl_kwargs["progress_cb"] = ctx.progress_cb
            if ctx.cancel_event is not None:
                dl_kwargs["cancel_event"] = ctx.cancel_event
            return jupyter.download_directory(
                self.client,
                runtime_name,
                remote_path,
                local_path,
                **dl_kwargs,
            )
        f_kwargs: dict[str, Any] = {}
        if ctx.progress_cb is not None:
            f_kwargs["progress_cb"] = ctx.progress_cb
        if ctx.cancel_event is not None:
            f_kwargs["cancel_event"] = ctx.cancel_event
        return jupyter.download_file(self.client, runtime_name, remote_path, local_path, **f_kwargs)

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

    def _start_held_job(self, runtime_name: str, job_id: str, start_code: str) -> dict[str, Any]:
        """Start a detached job in a dedicated `held-*` kernel session that stays busy.

        Because the start cell waits until the job finishes, a start window timeout is normal;
        a new `meta.json` read via Jupyter REST confirms the launch.
        """
        with contextlib.suppress(Exception):
            jupyter.cleanup_idle_held_sessions(self.client, runtime_name)

        def _read_meta() -> dict[str, Any] | None:
            try:
                return jobs.get_job_status(self.client, runtime_name, job_id, tail_bytes=0)
            except Exception:
                return None

        before = _read_meta() or {}
        session_id = f"{jupyter.HELD_SESSION_PREFIX}{uuid.uuid4().hex[:12]}"
        session_name = f"{runtime_name}/sessions/{session_id}"
        ctx = current_call_context()
        if ctx.progress_cb is not None:
            ctx.progress_cb(
                0.0,
                float(HOLD_START_WINDOW_S),
                f"Starting hold_kernel job {job_id!r} (up to {HOLD_START_WINDOW_S}s)...",
            )
        try:
            res = self.execute_in_session(
                session_name,
                start_code,
                max_continuations=1,
                stream_timeout_s=HOLD_START_WINDOW_S,
            )
            return {**res, "session": session_name}
        except RequestCancelledError:
            raise
        except RuntimeError as exc:
            if not _is_transient_stream_error(f"{exc!r} {exc.__cause__!r}"):
                raise
        started = time.monotonic()
        deadline = started + HOLD_CONFIRM_TIMEOUT_S
        while True:
            meta = _read_meta()
            if meta is not None and meta.get("started_at") != before.get("started_at"):
                return {"ok": True, "stdout": json.dumps(meta), "session": session_name}
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    f"The start of job {job_id!r} is not confirmed. It can still start: check "
                    "job(action='status') before starting a second time."
                )
            if ctx.progress_cb is not None:
                elapsed = round(time.monotonic() - started, 1)
                ctx.progress_cb(
                    min(elapsed, HOLD_CONFIRM_TIMEOUT_S),
                    HOLD_CONFIRM_TIMEOUT_S,
                    f"Waiting for hold_kernel job {job_id!r} metadata confirmation...",
                )
            ctx.sleep(1.0, "job start confirmation")

    def handle_job(self, args: dict[str, Any]) -> dict[str, Any]:
        action = str(args.get("action", "")).strip().lower()
        if action == "start":
            self._require_explicit_target(args, action_name="job(start)", allow_runtime=False)
            raw_code = str(args.get("code", "") or "")
            path_arg = args.get("path")
            command_arg = args.get("command")
            if path_arg and str(path_arg).strip():
                if raw_code.strip() or command_arg:
                    raise ValueError(
                        "action='start' accepts only one of 'code', 'path', or 'command'"
                    )
                script_path = Path(str(path_arg)).expanduser().resolve()
                if not script_path.is_file():
                    raise FileNotFoundError(f"Script not found: {script_path}")
                raw_code = script_path.read_text(encoding="utf-8")

            job_id = (
                jobs.validate_job_id(str(args["job_id"]))
                if args.get("job_id")
                else jobs.generate_job_id()
            )
            script_args = [str(x) for x in (args.get("args") or [])]
            workdir = str(args["workdir"]) if args.get("workdir") else None
            post_command = str(args["post_command"]) if args.get("post_command") else None
            hold_kernel = bool(args.get("hold_kernel", False))
            policy_raw = args.get("delete_runtime_on")
            if policy_raw is not None and str(policy_raw).strip():
                delete_policy = validate_delete_policy(str(policy_raw))
            elif bool(args.get("delete_runtime_on_exit", False)):
                delete_policy = "on_finish"
            else:
                delete_policy = "never"
            delete_on_exit = delete_policy != "never"
            spec = str(args.get("spec", "auto")).strip() or "auto"
            slot = args.get("slot")
            slot_str = str(slot) if slot else None
            start_code = jobs.build_job_start_code(
                job_id,
                source_code=raw_code if raw_code.strip() else None,
                command=command_arg,
                script_args=script_args,
                workdir=workdir,
                post_command=post_command,
                hold_kernel=hold_kernel,
            )
            with self._slot_lock(self._resolve_lock_key(slot_str, spec)):
                ensured = self.ensure_runtime_and_session(
                    spec=spec,
                    new_session=False,
                    slot=slot_str,
                )
                if hold_kernel:
                    exec_res = self._start_held_job(ensured["runtime"], job_id, start_code)
                elif self._main_kernel_busy(ensured["runtime"]):
                    raise RuntimeError(
                        f"Main Jupyter kernel on {ensured['runtime']} is currently busy; "
                        "wait for it to finish or use a separate slot before starting a new job."
                    )
                else:
                    exec_res = self.execute_in_session(
                        ensured["session"], start_code, max_continuations=1
                    )
            if not exec_res["ok"]:
                detail = exec_res["stderr"] or exec_res["error"] or "failed to launch job"
                raise RuntimeError(f"Failed to start detached job {job_id!r}: {detail}")
            meta: dict[str, Any] = {}
            with contextlib.suppress(json.JSONDecodeError):
                meta = json.loads(exec_res["stdout"].strip())
            if meta.get("startup_error"):
                raise RuntimeError(
                    f"Failed to start detached job {job_id!r}: {meta['startup_error']}"
                )
            resolved_job_id = str(meta.get("job_id") or job_id)
            if delete_on_exit:

                def _save_jw(
                    lc: dict[str, Any],
                    _jid: str = resolved_job_id,
                    _pol: str = delete_policy,
                ) -> None:
                    jw = lc.setdefault("job_watches", {})
                    if isinstance(jw, dict):
                        jw[_jid] = {
                            "policy": _pol,
                            "last_status": str(meta.get("status", "running")),
                            "last_poll_at": None,
                            "missing_count": 0,
                        }

                self._mutate_slot_lifecycle(ensured["slot"], _save_jw)
                if self._daemon_mode:
                    daemon.ensure_daemon_running(self.settings)
                else:
                    self.lifecycle.watch_job_exit_delete(
                        ensured["slot"],
                        ensured["runtime"],
                        resolved_job_id,
                        policy=delete_policy,
                        poll_status_fn=lambda rt, jid: jobs.get_job_status(
                            self.client, rt, jid, tail_bytes=0
                        ),
                        delete_fn=lambda s, rt: self._delete_runtime_internal(s, rt),
                    )
            meta.update(
                {
                    "ok": True,
                    "job_id": resolved_job_id,
                    "slot": ensured["slot"],
                    "runtime": ensured["runtime"],
                    "session": exec_res.get("session", ensured["session"]),
                    "spec": ensured["spec"],
                    "hold_kernel": hold_kernel,
                    "delete_runtime_on": delete_policy,
                    "delete_runtime_on_exit": delete_on_exit,
                }
            )
            return meta

        if action == "list" and bool(args.get("all_slots", False)):
            tail_lines = int(args.get("tail_lines", 0) or 0)
            tail_bytes = int(args.get("tail_bytes", 4096) or 4096)
            return self._list_jobs_all_slots(tail_lines=tail_lines, tail_bytes=tail_bytes)

        self._require_explicit_target(args, action_name=f"job({action})", allow_runtime=True)
        runtime_name = resolve_runtime_name(self.state, args.get("runtime"), args.get("slot"))
        if action == "list":
            tail_lines = int(args.get("tail_lines", 0) or 0)
            tail_bytes = int(args.get("tail_bytes", 4096) or 4096)
            if tail_lines > 0:
                res = jobs.list_jobs(
                    self.client,
                    runtime_name,
                    tail_lines=tail_lines,
                    tail_bytes=tail_bytes,
                )
            else:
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
        if action == "watch":
            policy_raw = args.get("delete_runtime_on")
            if policy_raw is not None and str(policy_raw).strip():
                delete_policy = validate_delete_policy(str(policy_raw))
            elif "delete_runtime_on_exit" in args:
                delete_policy = "on_finish" if bool(args.get("delete_runtime_on_exit")) else "never"
            else:
                delete_policy = "on_finish"
            slot_arg = args.get("slot")
            slot_key = str(slot_arg).strip() if slot_arg and str(slot_arg).strip() else ""
            if not slot_key:
                reg = self.state.load()
                for k, v in (reg.get("slots") or {}).items():
                    if isinstance(v, dict) and v.get("runtime") == runtime_name:
                        slot_key = k
                        break
            if not slot_key:
                slot_key = runtime_name
            if delete_policy == "never":

                def _rm_jw(lc: dict[str, Any], _jid: str = job_id) -> None:
                    jw = lc.get("job_watches")
                    if isinstance(jw, dict):
                        jw.pop(_jid, None)
                        if not jw:
                            lc.pop("job_watches", None)

                self._mutate_slot_lifecycle(slot_key, _rm_jw)
                self.lifecycle.cancel_job_watch(slot=slot_key, runtime=runtime_name, job_id=job_id)
                return {
                    "ok": True,
                    "job_id": job_id,
                    "slot": slot_key,
                    "runtime": runtime_name,
                    "delete_runtime_on": "never",
                    "delete_runtime_on_exit": False,
                }

            def _set_jw(
                lc: dict[str, Any],
                _jid: str = job_id,
                _pol: str = delete_policy,
            ) -> None:
                jw = lc.setdefault("job_watches", {})
                if isinstance(jw, dict):
                    jw[_jid] = {
                        "policy": _pol,
                        "last_status": "running",
                        "last_poll_at": None,
                        "missing_count": 0,
                    }

            self._mutate_slot_lifecycle(slot_key, _set_jw)
            if self._daemon_mode:
                daemon.ensure_daemon_running(self.settings)
                return {
                    "ok": True,
                    "job_id": job_id,
                    "slot": slot_key,
                    "runtime": runtime_name,
                    "delete_runtime_on": delete_policy,
                    "delete_runtime_on_exit": True,
                }
            watch_res = self.lifecycle.watch_job_exit_delete(
                slot_key,
                runtime_name,
                job_id,
                policy=delete_policy,
                poll_status_fn=lambda rt, jid: jobs.get_job_status(
                    self.client, rt, jid, tail_bytes=0
                ),
                delete_fn=lambda s, rt: self._delete_runtime_internal(s, rt),
            )
            return {
                "ok": True,
                "job_id": job_id,
                "slot": slot_key,
                "runtime": runtime_name,
                "delete_runtime_on": watch_res["policy"],
                "delete_runtime_on_exit": watch_res["enabled"],
            }
        if action == "kill":
            force = bool(args.get("force", False))
            keep_runtime = bool(args.get("keep_runtime", True))
            slot = args.get("slot")
            slot_str = str(slot) if slot else None
            canceled_watches: list[str] = []
            if keep_runtime:
                canceled_watches = self.lifecycle.cancel_job_watch(
                    runtime=runtime_name,
                    job_id=job_id,
                )
                reg_k = self.state.load()
                for sk, sv in (reg_k.get("slots") or {}).items():
                    if isinstance(sv, dict) and sv.get("runtime") == runtime_name:
                        removed_flag: list[bool] = []

                        def _rm_persisted(
                            lc: dict[str, Any],
                            _jid: str = job_id,
                            _rf: list[bool] = removed_flag,
                        ) -> None:
                            jw = lc.get("job_watches")
                            if isinstance(jw, dict) and _jid in jw:
                                jw.pop(_jid, None)
                                _rf.append(True)
                                if not jw:
                                    lc.pop("job_watches", None)

                        self._mutate_slot_lifecycle(sk, _rm_persisted)
                        if removed_flag and job_id not in canceled_watches:
                            canceled_watches.append(job_id)
            with self._slot_lock(slot_str or runtime_name):
                if self._main_kernel_busy(runtime_name):
                    raise RuntimeError(
                        f"Main Jupyter kernel on {runtime_name} is currently busy; "
                        "interrupt it via inspect(action='interrupt') or wait before killing "
                        f"job {job_id!r}."
                    )
                session_name = self._resolve_session_for_runtime(runtime_name, slot=slot_str)
                kill_code = jobs.build_job_kill_code(job_id, force=force)
                exec_res = self.execute_in_session(session_name, kill_code, max_continuations=1)
            if not exec_res["ok"]:
                detail = exec_res["stderr"] or exec_res["error"] or "failed to kill job"
                raise RuntimeError(f"Failed to kill job {job_id!r}: {detail}")
            with contextlib.suppress(Exception):
                jupyter.cleanup_idle_held_sessions(self.client, runtime_name)
            parsed: dict[str, Any] = {"ok": True, "job_id": job_id}
            with contextlib.suppress(json.JSONDecodeError):
                parsed = json.loads(exec_res["stdout"].strip())
            parsed["runtime"] = runtime_name
            parsed["keep_runtime"] = keep_runtime
            if canceled_watches:
                parsed["canceled_auto_delete"] = True
            return parsed

        raise ValueError(
            f"Unknown job action {action!r}; "
            "expected one of: start, status, logs, list, kill, watch"
        )

    def _list_jobs_all_slots(
        self,
        *,
        tail_lines: int = 0,
        tail_bytes: int = 4096,
    ) -> dict[str, Any]:
        rt_res = self.client.call_tool("list_runtimes", {}, timeout_s=60)
        active_names = _extract_active_runtime_names(rt_res["structured"] or rt_res["text"])
        reg = self.state.load()
        now = time.time()
        slot_items = [
            (slot_name, entry)
            for slot_name, entry in (reg.get("slots") or {}).items()
            if isinstance(entry, dict) and entry.get("runtime")
        ]

        def _inspect_slot(slot_name: str, entry: dict[str, Any]) -> tuple[str, dict[str, Any]]:
            rt_name = str(entry.get("runtime", ""))
            created_at = entry.get("created_at")
            base: dict[str, Any] = {
                "runtime": rt_name,
                "spec": entry.get("spec"),
            }
            if isinstance(created_at, (int, float)):
                base["uptime_minutes"] = round(max(0.0, (now - float(created_at)) / 60.0), 1)
            lifecycle_info = self._merged_slot_lifecycle(slot_name, entry)
            if lifecycle_info:
                base.update(lifecycle_info)
            if active_names is not None and rt_name not in active_names:
                base["stale"] = True
                base["kernel_state"] = "terminated"
                base["jobs"] = []
                return slot_name, base
            base["stale"] = False
            try:
                base["kernel_state"] = self._probe_kernel_state(rt_name)
                if tail_lines > 0:
                    listed = jobs.list_jobs(
                        self.client,
                        rt_name,
                        tail_lines=tail_lines,
                        tail_bytes=tail_bytes,
                    )
                else:
                    listed = jobs.list_jobs(self.client, rt_name)
                base["jobs"] = listed.get("jobs", [])
            except Exception as exc:
                base["error"] = redact_secrets(str(exc)[:200])
                base["jobs"] = []
            return slot_name, base

        slots_out: dict[str, Any] = {}
        if len(slot_items) <= 1:
            for slot_name, entry in slot_items:
                k, v = _inspect_slot(slot_name, entry)
                slots_out[k] = v
        else:
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=min(8, len(slot_items)),
                thread_name_prefix="colab-fleet",
            ) as pool:
                futs = [pool.submit(_inspect_slot, sn, en) for sn, en in slot_items]
                for fut in futs:
                    k, v = fut.result()
                    slots_out[k] = v
        return {"ok": True, "all_slots": True, "slots": slots_out}

    def handle_connect_drive(self, args: dict[str, Any]) -> dict[str, Any]:
        self._require_explicit_target(args, action_name="connect_drive", allow_runtime=False)
        min_ttl_raw = args.get("min_ttl_seconds")
        min_ttl_seconds = (
            drive.DEFAULT_MIN_TOKEN_TTL_S if min_ttl_raw is None else max(0, int(min_ttl_raw))
        )
        force_refresh = bool(args.get("force_refresh", False))
        verify_quota = bool(args.get("verify_quota", True))
        auto_refresh_raw = args.get("auto_refresh_minutes")
        auto_refresh_minutes = None if auto_refresh_raw is None else int(auto_refresh_raw)
        tok = drive.mint_ephemeral_drive_token(
            self.settings.drive_token_file,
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
            if self._main_kernel_busy(ensured["runtime"]):
                raise RuntimeError(
                    f"Main Jupyter kernel on {ensured['runtime']} is currently busy; cannot "
                    "inject Drive token into a blocked kernel. Use `job` for long tasks "
                    "so the main kernel stays idle for live token refreshes."
                )
            connect_code = drive.build_drive_connect_code(
                tok,
                deploy_client=True,
                verify_quota=verify_quota,
            )
            exec_res = self.execute_in_session(
                ensured["session"],
                connect_code,
                max_continuations=1,
                redact_values=(tok.access_token, tok.ram_payload_json),
            )
        if not exec_res["ok"]:
            detail = redact_secrets(
                str(exec_res["stderr"] or exec_res["error"] or "unknown error"),
                (tok.access_token, tok.ram_payload_json),
            )
            raise RuntimeError(f"Drive connection failed in Colab: {detail}")
        quota_text = exec_res["stdout"].strip() if verify_quota else ""
        out: dict[str, Any] = {
            "ok": True,
            "slot": ensured["slot"],
            "runtime": ensured["runtime"],
            "session": ensured["session"],
            "mode": "ephemeral_access_token_in_ram_only",
            "token_path": drive.EPHEMERAL_SHM_DRIVE_TOKEN,
            "client_module": drive.REMOTE_MODULE_NAME,
            "token_expiry": tok.expiry,
            "ttl_seconds": tok.ttl_seconds,
            "token_refreshed": tok.refreshed,
            "verified_remote_quota": verify_quota,
        }
        if quota_text:
            out["drive_quota"] = quota_text
        if auto_refresh_minutes is not None:
            mins = int(auto_refresh_minutes)
            if mins == 0:
                self._mutate_slot_lifecycle(
                    ensured["slot"],
                    lambda lc: lc.pop("drive_auto_refresh", None),
                )
                self.lifecycle.cancel_drive_auto_refresh(ensured["slot"])
                out["auto_refresh"] = {"enabled": False, "auto_refresh_minutes": 0}
            elif mins < MIN_DRIVE_AUTO_REFRESH_MINUTES or mins > MAX_DRIVE_AUTO_REFRESH_MINUTES:
                raise ValueError(
                    f"auto_refresh_minutes must be 0 or between {MIN_DRIVE_AUTO_REFRESH_MINUTES} "
                    f"and {MAX_DRIVE_AUTO_REFRESH_MINUTES}, got {mins}"
                )
            else:
                next_at = time.time() + (float(mins) * 60.0)

                def _save_dr(
                    lc: dict[str, Any],
                    _mins: int = mins,
                    _ttl: int = min_ttl_seconds,
                    _next: float = next_at,
                    _exp: str = tok.expiry,
                ) -> None:
                    lc["drive_auto_refresh"] = {
                        "every_minutes": _mins,
                        "min_ttl_seconds": _ttl,
                        "next_refresh_at": _next,
                        "refreshes": 0,
                        "last_refresh_at": time.time(),
                        "last_token_expiry": _exp,
                        "last_error": "",
                    }

                self._mutate_slot_lifecycle(ensured["slot"], _save_dr)
                if self._daemon_mode:
                    daemon_info = daemon.ensure_daemon_running(self.settings)
                    out["auto_refresh"] = {
                        "enabled": True,
                        "auto_refresh_minutes": mins,
                        "persistent": True,
                        "daemon": daemon_info,
                    }
                else:
                    out["auto_refresh"] = self.lifecycle.set_drive_auto_refresh(
                        ensured["slot"],
                        ensured["runtime"],
                        ensured["session"],
                        mins,
                        min_ttl_seconds=min_ttl_seconds,
                        probe_kernel_state=self._probe_main_kernel_state,
                        refresh_fn=self._background_drive_refresh,
                    )
        return out

    def handle_inject_secret(self, args: dict[str, Any]) -> dict[str, Any]:
        self._require_explicit_target(args, action_name="inject_secret", allow_runtime=False)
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
            if self._main_kernel_busy(ensured["runtime"]):
                raise RuntimeError(
                    f"Main Jupyter kernel on {ensured['runtime']} is currently busy; cannot "
                    "inject secret into a blocked kernel. Use `job` for long tasks or wait "
                    "until the kernel is idle."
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
                    self.lifecycle.cancel_slot(key)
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
        self._require_explicit_target(args, action_name="delete", allow_runtime=True)
        target = args.get("runtime")
        slot = args.get("slot")
        slot_str = str(slot) if slot else None
        runtime_name = resolve_runtime_name(
            self.state,
            str(target) if target else None,
            slot_str,
        )
        return self._delete_runtime_internal(slot_str, runtime_name)

    def tool_registry(self) -> dict[str, dict[str, Any]]:
        """Return complete MCP tool metadata + bound handler dispatch map."""
        return build_tool_registry(self)


ToolHandler = Callable[[dict[str, Any]], dict[str, Any]]
