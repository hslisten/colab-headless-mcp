"""Cross-session detached lifecycle daemon driven by `colab_runtime_state.json`.

A single daemon instance per `config_dir` holds an exclusive OS advisory lock on
`colab_daemon.lock`, watches persisted `lifecycle` policies (bounded keepalive,
Drive token auto-refresh, and job-exit auto-delete with retries) across MCP stdio
restarts and one-shot CLI invocations, and exits automatically once no policies remain.
"""

from __future__ import annotations

import contextlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from colab_headless_mcp import __version__, jobs
from colab_headless_mcp.auth import write_private_json
from colab_headless_mcp.config import Settings, redact_secrets
from colab_headless_mcp.lifecycle import (
    DEFAULT_KEEPALIVE_INTERVAL_S,
    JOB_DELETE_POLICIES,
    TERMINAL_JOB_STATUSES,
    delete_with_retries,
)
from colab_headless_mcp.state import (
    StateStore,
    acquire_exclusive_lock,
    has_active_lifecycle_policies,
    release_lock,
)

if TYPE_CHECKING:
    from colab_headless_mcp.tools import ColabService

DEFAULT_TICK_SECONDS = 10.0
DEFAULT_IDLE_EXIT_TICKS = 3
DEFAULT_JOB_POLL_INTERVAL_S = 30.0
DEFAULT_BUSY_RETRY_S = 60.0
DEFAULT_DAEMON_DELETE_BACKOFF_S: tuple[float, ...] = (5.0, 15.0, 30.0)
MAX_LOG_BYTES = 1 * 1024 * 1024


def _stop_sentinel_path(settings: Settings) -> Path:
    return settings.config_dir / "colab_daemon.stop"


def _daemon_lock_path(settings: Settings) -> Path:
    return settings.daemon_lock_file or (settings.config_dir / "colab_daemon.lock")


def _daemon_state_path(settings: Settings) -> Path:
    return settings.daemon_state_file or (settings.config_dir / "colab_daemon.json")


def _daemon_log_path(settings: Settings) -> Path:
    return settings.daemon_log_file or (settings.config_dir / "colab_daemon.log")


def _log_line(settings: Settings, message: str) -> None:
    log_path = _daemon_log_path(settings)
    with contextlib.suppress(OSError):
        if os.name == "posix":
            log_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        else:
            log_path.parent.mkdir(parents=True, exist_ok=True)
        if log_path.is_file() and log_path.stat().st_size > MAX_LOG_BYTES:
            log_path.write_text("", encoding="utf-8")
        safe_msg = redact_secrets(message.rstrip())
        stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        line = f"[{stamp}] {safe_msg}\n"
        if os.name == "posix":
            fd = os.open(str(log_path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            with os.fdopen(fd, "a", encoding="utf-8") as fh:
                fh.write(line)
        else:
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(line)


def is_daemon_locked(settings: Settings) -> bool:
    """Return True if another process currently holds the daemon exclusive lock."""
    lock_path = _daemon_lock_path(settings)
    if not lock_path.exists():
        return False
    try:
        with lock_path.open("a+", encoding="utf-8") as fh:
            if acquire_exclusive_lock(fh, nonblocking=True):
                release_lock(fh)
                return False
            return True
    except OSError:
        return False


def get_daemon_status(settings: Settings) -> dict[str, Any]:
    """Return non-blocking status snapshot for this config directory's lifecycle daemon."""
    running = is_daemon_locked(settings)
    state_path = _daemon_state_path(settings)
    info: dict[str, Any] = {"running": running}
    if state_path.is_file():
        with contextlib.suppress(OSError, json.JSONDecodeError):
            raw = json.loads(state_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                if raw.get("pid") is not None:
                    info["pid"] = int(raw["pid"])
                if raw.get("version"):
                    info["version"] = str(raw["version"])
                hb = raw.get("heartbeat_at")
                if isinstance(hb, (int, float)):
                    info["heartbeat_age_s"] = round(max(0.0, time.time() - float(hb)), 1)
                if raw.get("started_at") is not None:
                    info["started_at"] = raw["started_at"]
    if not running:
        info.pop("heartbeat_age_s", None)
    return info


def ensure_daemon_running(settings: Settings, *, wait_s: float = 1.5) -> dict[str, Any]:
    """Spawn the detached lifecycle daemon if not already running for `settings.config_dir`."""
    status = get_daemon_status(settings)
    if status["running"]:
        return status

    _stop_sentinel_path(settings).unlink(missing_ok=True)
    log_path = _daemon_log_path(settings)
    if os.name == "posix":
        log_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        if log_path.is_file() and log_path.stat().st_size > MAX_LOG_BYTES:
            log_path.write_text("", encoding="utf-8")
        log_fd = os.open(str(log_path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        log_fh: Any = os.fdopen(log_fd, "ab")
    else:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        if log_path.is_file() and log_path.stat().st_size > MAX_LOG_BYTES:
            log_path.write_text("", encoding="utf-8")
        log_fh = log_path.open("ab")

    cmd = [
        sys.executable,
        "-m",
        "colab_headless_mcp.cli",
        "--config-dir",
        str(settings.config_dir),
        "daemon",
        "run",
    ]
    env = os.environ.copy()
    env["COLAB_MCP_DAEMON_MODE"] = "daemon"

    popen_kwargs: dict[str, Any] = {
        "stdin": subprocess.DEVNULL,
        "stdout": log_fh,
        "stderr": log_fh,
        "env": env,
        "close_fds": True,
    }
    if sys.platform == "win32":
        creationflags = (
            getattr(subprocess, "DETACHED_PROCESS", 0x00000008)
            | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
            | getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        )
        popen_kwargs["creationflags"] = creationflags
    else:
        popen_kwargs["start_new_session"] = True

    try:
        subprocess.Popen(cmd, **popen_kwargs)
    finally:
        with contextlib.suppress(OSError):
            log_fh.close()

    deadline = time.monotonic() + max(0.0, wait_s)
    while time.monotonic() < deadline:
        cur = get_daemon_status(settings)
        if cur["running"]:
            return cur
        time.sleep(0.05)
    return get_daemon_status(settings)


def stop_daemon(settings: Settings, *, timeout_s: float = 5.0) -> dict[str, Any]:
    """Signal the lifecycle daemon to stop cleanly and wait until its lock releases."""
    before = get_daemon_status(settings)
    if not before["running"]:
        _stop_sentinel_path(settings).unlink(missing_ok=True)
        return {"ok": True, "stopped": False, "reason": "not_running"}

    sentinel = _stop_sentinel_path(settings)
    sentinel.parent.mkdir(parents=True, exist_ok=True)
    sentinel.write_text(str(time.time()), encoding="utf-8")

    pid = before.get("pid")
    if sys.platform != "win32" and isinstance(pid, int) and pid > 0:
        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
            os.kill(pid, signal.SIGTERM)

    deadline = time.monotonic() + max(0.1, timeout_s)
    stopped = False
    while time.monotonic() < deadline:
        if not is_daemon_locked(settings):
            stopped = True
            break
        time.sleep(0.05)

    with contextlib.suppress(OSError):
        sentinel.unlink(missing_ok=True)
    return {"ok": True, "stopped": stopped, "pid": pid}


class LifecycleDaemon:
    """State-file-driven single-instance daemon executing persisted slot lifecycle policies."""

    def __init__(
        self,
        settings: Settings,
        *,
        service: ColabService | None = None,
        tick_seconds: float = DEFAULT_TICK_SECONDS,
        idle_exit_ticks: int = DEFAULT_IDLE_EXIT_TICKS,
        keepalive_interval_s: float = DEFAULT_KEEPALIVE_INTERVAL_S,
        job_poll_interval_s: float = DEFAULT_JOB_POLL_INTERVAL_S,
        busy_retry_s: float = DEFAULT_BUSY_RETRY_S,
        delete_retry_backoff_s: Sequence[float] = DEFAULT_DAEMON_DELETE_BACKOFF_S,
    ) -> None:
        self.settings = settings
        self._service = service
        self._tick_seconds = max(0.02, float(tick_seconds))
        self._idle_exit_ticks = max(1, int(idle_exit_ticks))
        self._keepalive_interval_s = max(0.01, float(keepalive_interval_s))
        self._job_poll_interval_s = max(0.01, float(job_poll_interval_s))
        self._busy_retry_s = max(0.01, float(busy_retry_s))
        self._delete_retry_backoff_s = tuple(float(x) for x in delete_retry_backoff_s)
        self._stop_event = threading.Event()
        self._started_at = time.time()

    def _get_service(self) -> ColabService:
        if self._service is None:
            from colab_headless_mcp.tools import ColabService

            self._service = ColabService(self.settings, daemon_mode=False)
        return self._service

    def _write_heartbeat(self) -> None:
        payload = {
            "pid": os.getpid(),
            "started_at": self._started_at,
            "heartbeat_at": time.time(),
            "version": __version__,
        }
        with contextlib.suppress(OSError):
            write_private_json(_daemon_state_path(self.settings), payload)

    def _mutate_slot_lifecycle(
        self,
        store: StateStore,
        slot: str,
        runtime: str,
        mutator: Callable[[dict[str, Any]], None],
    ) -> None:
        def _apply(reg: dict[str, Any]) -> None:
            slots = reg.get("slots") or {}
            entry = slots.get(slot)
            if not isinstance(entry, dict) or entry.get("runtime") != runtime:
                return
            lc = entry.setdefault("lifecycle", {})
            if not isinstance(lc, dict):
                lc = {}
                entry["lifecycle"] = lc
            mutator(lc)
            if not lc:
                entry.pop("lifecycle", None)

        store.update(_apply)

    def _resilient_delete(
        self,
        svc: ColabService,
        slot: str,
        runtime: str,
        on_error: Callable[[int, str], None],
    ) -> bool:
        return delete_with_retries(
            lambda s, rt: svc._delete_runtime_internal(s, rt),
            slot,
            runtime,
            max_attempts=max(1, len(self._delete_retry_backoff_s)),
            backoff_s=self._delete_retry_backoff_s,
            stop_event=self._stop_event,
            on_error=on_error,
        )

    def run_once(self, *, now: float | None = None) -> bool:
        """Execute one sweep over all persisted slot policies. Returns True if any stay active."""
        ts = time.time() if now is None else float(now)
        svc = self._get_service()
        store = svc.state
        reg = store.load()
        slots = dict(reg.get("slots") or {})

        for slot, raw_entry in slots.items():
            if self._stop_event.is_set():
                break
            if not isinstance(raw_entry, dict):
                continue
            runtime = str(raw_entry.get("runtime") or "")
            session = str(raw_entry.get("session") or "")
            lc = raw_entry.get("lifecycle")
            if not runtime or not isinstance(lc, dict) or not lc:
                continue

            deleted_slot = False

            # 1. Bounded keepalive
            ka = lc.get("keepalive")
            if isinstance(ka, dict) and ka.get("deadline_epoch") is not None:
                deadline = float(ka["deadline_epoch"])
                auto_del = bool(ka.get("auto_delete_on_expire", False))
                if ts >= deadline or ka.get("pending_delete"):
                    if auto_del:
                        errors: list[str] = []

                        def _on_ka_err(
                            _attempt: int,
                            err: str,
                            _errs: list[str] = errors,
                            _slot: str = slot,
                            _rt: str = runtime,
                        ) -> None:
                            _errs.append(err)
                            _log_line(self.settings, f"keepalive delete {_slot} ({_rt}): {err}")

                        if self._resilient_delete(svc, slot, runtime, _on_ka_err):
                            deleted_slot = True
                        else:
                            last_err = errors[-1] if errors else "delete failed"

                            def _mark_ka_pending(
                                cur_lc: dict[str, Any], _err: str = last_err
                            ) -> None:
                                cur_ka = cur_lc.get("keepalive")
                                if isinstance(cur_ka, dict):
                                    cur_ka["pending_delete"] = True
                                    cur_ka["delete_attempts"] = (
                                        int(cur_ka.get("delete_attempts", 0) or 0) + 1
                                    )
                                    cur_ka["last_error"] = _err

                            self._mutate_slot_lifecycle(store, slot, runtime, _mark_ka_pending)
                    else:
                        self._mutate_slot_lifecycle(
                            store, slot, runtime, lambda cur_lc: cur_lc.pop("keepalive", None)
                        )
                else:
                    last_ping = ka.get("last_ping_at")
                    if last_ping is None or ts - float(last_ping) >= self._keepalive_interval_s:
                        kstate = svc._probe_kernel_state(runtime)
                        if kstate in ("terminated", "none"):
                            self._mutate_slot_lifecycle(
                                store, slot, runtime, lambda cur_lc: cur_lc.pop("keepalive", None)
                            )
                        elif kstate == "busy":

                            def _skip_busy(cur_lc: dict[str, Any], _ts: float = ts) -> None:
                                cur_ka = cur_lc.get("keepalive")
                                if isinstance(cur_ka, dict):
                                    cur_ka["skipped_busy"] = (
                                        int(cur_ka.get("skipped_busy", 0) or 0) + 1
                                    )
                                    cur_ka["last_ping_at"] = _ts

                            self._mutate_slot_lifecycle(store, slot, runtime, _skip_busy)
                        elif session:
                            try:
                                svc._ping_session_noop(session)

                                def _ping_ok(cur_lc: dict[str, Any], _ts: float = ts) -> None:
                                    cur_ka = cur_lc.get("keepalive")
                                    if isinstance(cur_ka, dict):
                                        cur_ka["pings"] = int(cur_ka.get("pings", 0) or 0) + 1
                                        cur_ka["last_ping_at"] = _ts
                                        cur_ka["last_error"] = ""

                                self._mutate_slot_lifecycle(store, slot, runtime, _ping_ok)
                            except Exception as exc:
                                err_txt = redact_secrets(str(exc)[:200])
                                _log_line(self.settings, f"keepalive ping {slot}: {err_txt}")

                                def _ping_err(cur_lc: dict[str, Any], _err: str = err_txt) -> None:
                                    cur_ka = cur_lc.get("keepalive")
                                    if isinstance(cur_ka, dict):
                                        cur_ka["last_error"] = _err

                                self._mutate_slot_lifecycle(store, slot, runtime, _ping_err)

            if deleted_slot:
                continue

            # 2. Drive token auto-refresh
            dr = lc.get("drive_auto_refresh")
            if isinstance(dr, dict) and int(dr.get("every_minutes", 0) or 0) > 0:
                next_at = float(dr.get("next_refresh_at", 0.0) or 0.0)
                if ts >= next_at:
                    every_min = int(dr["every_minutes"])
                    min_ttl = int(dr.get("min_ttl_seconds", 2400) or 2400)
                    kstate = svc._probe_kernel_state(runtime)
                    if kstate in ("terminated", "none"):
                        self._mutate_slot_lifecycle(
                            store,
                            slot,
                            runtime,
                            lambda cur_lc: cur_lc.pop("drive_auto_refresh", None),
                        )
                    elif kstate == "busy" and svc._main_kernel_busy(runtime):

                        def _defer_busy(cur_lc: dict[str, Any], _ts: float = ts) -> None:
                            cur_dr = cur_lc.get("drive_auto_refresh")
                            if isinstance(cur_dr, dict):
                                cur_dr["next_refresh_at"] = _ts + self._busy_retry_s

                        self._mutate_slot_lifecycle(store, slot, runtime, _defer_busy)
                    elif session:
                        try:
                            ref = svc._background_drive_refresh(slot, runtime, session, min_ttl)
                            exp = str(ref.get("token_expiry", ""))

                            def _ref_ok(
                                cur_lc: dict[str, Any],
                                _ts: float = ts,
                                _every: int = every_min,
                                _exp: str = exp,
                            ) -> None:
                                cur_dr = cur_lc.get("drive_auto_refresh")
                                if isinstance(cur_dr, dict):
                                    cur_dr["refreshes"] = int(cur_dr.get("refreshes", 0) or 0) + 1
                                    cur_dr["last_refresh_at"] = _ts
                                    cur_dr["last_token_expiry"] = _exp
                                    cur_dr["next_refresh_at"] = _ts + (_every * 60.0)
                                    cur_dr["last_error"] = ""

                            self._mutate_slot_lifecycle(store, slot, runtime, _ref_ok)
                        except Exception as exc:
                            err_txt = redact_secrets(str(exc)[:200])
                            _log_line(self.settings, f"drive refresh {slot}: {err_txt}")

                            def _ref_err(
                                cur_lc: dict[str, Any],
                                _ts: float = ts,
                                _err: str = err_txt,
                            ) -> None:
                                cur_dr = cur_lc.get("drive_auto_refresh")
                                if isinstance(cur_dr, dict):
                                    cur_dr["last_error"] = _err
                                    cur_dr["next_refresh_at"] = _ts + self._busy_retry_s

                            self._mutate_slot_lifecycle(store, slot, runtime, _ref_err)

            # 3. Job-exit auto-delete watchers
            jw = lc.get("job_watches")
            if isinstance(jw, dict):
                for job_id, raw_w in list(jw.items()):
                    if deleted_slot or self._stop_event.is_set():
                        break
                    if not isinstance(raw_w, dict):
                        continue
                    policy = str(raw_w.get("policy", "on_finish"))
                    delete_statuses = JOB_DELETE_POLICIES.get(policy, frozenset())
                    if not delete_statuses:

                        def _drop_never(cur_lc: dict[str, Any], _jid: str = job_id) -> None:
                            cur_jw = cur_lc.get("job_watches")
                            if isinstance(cur_jw, dict):
                                cur_jw.pop(_jid, None)
                                if not cur_jw:
                                    cur_lc.pop("job_watches", None)

                        self._mutate_slot_lifecycle(store, slot, runtime, _drop_never)
                        continue

                    if raw_w.get("pending_delete"):
                        errors = []

                        def _on_jw_retry_err(
                            _attempt: int,
                            err: str,
                            _errs: list[str] = errors,
                            _jid: str = job_id,
                            _slot: str = slot,
                            _rt: str = runtime,
                        ) -> None:
                            _errs.append(err)
                            _log_line(
                                self.settings,
                                f"job watch pending delete {_slot}/{_jid} ({_rt}): {err}",
                            )

                        if self._resilient_delete(svc, slot, runtime, _on_jw_retry_err):
                            deleted_slot = True
                        else:
                            last_err = errors[-1] if errors else "delete failed"

                            def _inc_jw_retry(
                                cur_lc: dict[str, Any],
                                _jid: str = job_id,
                                _err: str = last_err,
                            ) -> None:
                                cur_jw = cur_lc.get("job_watches")
                                if isinstance(cur_jw, dict) and isinstance(cur_jw.get(_jid), dict):
                                    cur_jw[_jid]["delete_attempts"] = (
                                        int(cur_jw[_jid].get("delete_attempts", 0) or 0) + 1
                                    )
                                    cur_jw[_jid]["last_error"] = _err

                            self._mutate_slot_lifecycle(store, slot, runtime, _inc_jw_retry)
                        continue

                    last_poll = raw_w.get("last_poll_at")
                    if last_poll is not None and ts - float(last_poll) < self._job_poll_interval_s:
                        continue

                    try:
                        meta = jobs.get_job_status(svc.client, runtime, job_id, tail_bytes=0)
                    except FileNotFoundError:
                        missing = int(raw_w.get("missing_count", 0) or 0) + 1

                        def _mark_missing(
                            cur_lc: dict[str, Any],
                            _jid: str = job_id,
                            _missing: int = missing,
                            _ts: float = ts,
                        ) -> None:
                            cur_jw = cur_lc.get("job_watches")
                            if not isinstance(cur_jw, dict):
                                return
                            if _missing >= 5:
                                cur_jw.pop(_jid, None)
                                if not cur_jw:
                                    cur_lc.pop("job_watches", None)
                            elif isinstance(cur_jw.get(_jid), dict):
                                cur_jw[_jid]["missing_count"] = _missing
                                cur_jw[_jid]["last_poll_at"] = _ts

                        self._mutate_slot_lifecycle(store, slot, runtime, _mark_missing)
                        continue
                    except Exception as exc:
                        err_txt = redact_secrets(str(exc)[:200])
                        _log_line(self.settings, f"job watch poll {slot}/{job_id}: {err_txt}")
                        continue

                    status = str(meta.get("status", "unknown"))
                    if status in TERMINAL_JOB_STATUSES:
                        if status in delete_statuses:
                            errors = []

                            def _on_jw_err(
                                _attempt: int,
                                err: str,
                                _errs: list[str] = errors,
                                _jid: str = job_id,
                                _slot: str = slot,
                                _rt: str = runtime,
                            ) -> None:
                                _errs.append(err)
                                _log_line(
                                    self.settings,
                                    f"job watch delete {_slot}/{_jid} ({_rt}): {err}",
                                )

                            if self._resilient_delete(svc, slot, runtime, _on_jw_err):
                                deleted_slot = True
                            else:
                                last_err = errors[-1] if errors else "delete failed"

                                def _mark_jw_pending(
                                    cur_lc: dict[str, Any],
                                    _jid: str = job_id,
                                    _err: str = last_err,
                                    _st: str = status,
                                ) -> None:
                                    cur_jw = cur_lc.get("job_watches")
                                    if isinstance(cur_jw, dict) and isinstance(
                                        cur_jw.get(_jid), dict
                                    ):
                                        cur_jw[_jid]["last_status"] = _st
                                        cur_jw[_jid]["pending_delete"] = True
                                        cur_jw[_jid]["delete_attempts"] = (
                                            int(cur_jw[_jid].get("delete_attempts", 0) or 0) + 1
                                        )
                                        cur_jw[_jid]["last_error"] = _err

                                self._mutate_slot_lifecycle(store, slot, runtime, _mark_jw_pending)
                        else:

                            def _drop_jw(cur_lc: dict[str, Any], _jid: str = job_id) -> None:
                                cur_jw = cur_lc.get("job_watches")
                                if isinstance(cur_jw, dict):
                                    cur_jw.pop(_jid, None)
                                    if not cur_jw:
                                        cur_lc.pop("job_watches", None)

                            self._mutate_slot_lifecycle(store, slot, runtime, _drop_jw)
                    else:

                        def _update_jw(
                            cur_lc: dict[str, Any],
                            _jid: str = job_id,
                            _st: str = status,
                            _ts: float = ts,
                        ) -> None:
                            cur_jw = cur_lc.get("job_watches")
                            if isinstance(cur_jw, dict) and isinstance(cur_jw.get(_jid), dict):
                                cur_jw[_jid]["last_status"] = _st
                                cur_jw[_jid]["last_poll_at"] = _ts
                                cur_jw[_jid]["missing_count"] = 0

                        self._mutate_slot_lifecycle(store, slot, runtime, _update_jw)

        return has_active_lifecycle_policies(store.load())

    def serve_forever(self) -> str:
        """Hold the exclusive lock and supervise persisted lifecycle policies until idle/stop."""
        lock_path = _daemon_lock_path(self.settings)
        if os.name == "posix":
            lock_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        else:
            lock_path.parent.mkdir(parents=True, exist_ok=True)

        with lock_path.open("a+", encoding="utf-8") as lock_fh:
            if not acquire_exclusive_lock(lock_fh, nonblocking=True):
                return "already_running"

            if threading.current_thread() is threading.main_thread():

                def _handle_sig(_signum: int, _frame: object) -> None:
                    self._stop_event.set()

                with contextlib.suppress(ValueError, OSError):
                    signal.signal(signal.SIGTERM, _handle_sig)
                with contextlib.suppress(ValueError, OSError):
                    signal.signal(signal.SIGINT, _handle_sig)

            sentinel = _stop_sentinel_path(self.settings)
            _log_line(self.settings, f"daemon started pid={os.getpid()} version={__version__}")
            idle_ticks = 0
            try:
                while not self._stop_event.is_set():
                    if sentinel.exists():
                        with contextlib.suppress(OSError):
                            sentinel.unlink(missing_ok=True)
                        _log_line(self.settings, "daemon stop sentinel detected; exiting")
                        return "stopped"
                    self._write_heartbeat()
                    try:
                        has_active = self.run_once()
                    except Exception as exc:
                        _log_line(self.settings, f"daemon tick error: {type(exc).__name__}: {exc}")
                        has_active = True
                    if has_active:
                        idle_ticks = 0
                    else:
                        idle_ticks += 1
                        if idle_ticks >= self._idle_exit_ticks:
                            _log_line(self.settings, "no active lifecycle policies; daemon exiting")
                            return "idle_exit"
                    self._stop_event.wait(self._tick_seconds)
                _log_line(self.settings, "daemon received stop signal; exiting")
                return "stopped"
            finally:
                with contextlib.suppress(OSError):
                    _daemon_state_path(self.settings).unlink(missing_ok=True)
                release_lock(lock_fh)
