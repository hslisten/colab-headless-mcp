"""Per-slot background lifecycle controllers: bounded keepalive, Drive token auto-refresh,
and job-exit runtime cleanup.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from colab_headless_mcp.config import redact_secrets

MAX_KEEPALIVE_MINUTES = 720
DEFAULT_KEEPALIVE_INTERVAL_S = 600.0
MIN_DRIVE_AUTO_REFRESH_MINUTES = 15
MAX_DRIVE_AUTO_REFRESH_MINUTES = 55
DEFAULT_JOB_WATCH_POLL_S = 30.0
DEFAULT_DELETE_RETRY_BACKOFF_S: tuple[float, ...] = (5.0, 15.0, 30.0, 60.0, 120.0)
TERMINAL_JOB_STATUSES: frozenset[str] = frozenset({"succeeded", "failed", "killed"})
JOB_DELETE_POLICIES: dict[str, frozenset[str]] = {
    "never": frozenset(),
    "on_finish": frozenset({"succeeded", "failed"}),
    "on_success": frozenset({"succeeded"}),
    "always": TERMINAL_JOB_STATUSES,
}


def delete_with_retries(
    delete_fn: Callable[[str, str], Any],
    slot: str,
    runtime: str,
    *,
    max_attempts: int = 5,
    backoff_s: Sequence[float] = DEFAULT_DELETE_RETRY_BACKOFF_S,
    stop_event: threading.Event | None = None,
    on_error: Callable[[int, str], None] | None = None,
) -> bool:
    """Invoke `delete_fn(slot, runtime)` with bounded exponential backoff retries.

    Treats returning `None` or a dict with truthy `ok` as success; records scrubbed errors
    via `on_error(attempt_number, error_text)` rather than silently swallowing failures.
    """
    attempts = max(1, int(max_attempts))
    for idx in range(attempts):
        if stop_event is not None and stop_event.is_set():
            return False
        try:
            res = delete_fn(slot, runtime)
            if isinstance(res, dict) and res.get("ok") is False:
                detail = redact_secrets(str(res.get("detail") or "delete returned ok=false")[:200])
                raise RuntimeError(detail)
            return True
        except Exception as exc:
            err_text = redact_secrets(f"{type(exc).__name__}: {exc}"[:200])
            if on_error is not None:
                on_error(idx + 1, err_text)
            if idx + 1 >= attempts:
                return False
            delay = float(backoff_s[min(idx, len(backoff_s) - 1)]) if backoff_s else 0.0
            if delay > 0:
                if stop_event is not None:
                    if stop_event.wait(delay):
                        return False
                else:
                    time.sleep(delay)
    return False


def validate_delete_policy(policy: str) -> str:
    cleaned = policy.strip().lower()
    if cleaned not in JOB_DELETE_POLICIES:
        allowed = ", ".join(JOB_DELETE_POLICIES)
        raise ValueError(f"Invalid delete_runtime_on policy {policy!r}; expected one of: {allowed}")
    return cleaned


@dataclass
class _KeepaliveEntry:
    slot: str
    runtime: str
    session: str
    deadline_monotonic: float
    deadline_epoch: float
    auto_delete_on_expire: bool
    stop_event: threading.Event = field(default_factory=threading.Event)
    thread: threading.Thread | None = None
    pings: int = 0
    skipped_busy: int = 0
    last_ping_at: float | None = None
    last_error: str = ""


@dataclass
class _DriveRefreshEntry:
    slot: str
    runtime: str
    session: str
    every_minutes: int
    min_ttl_seconds: int
    stop_event: threading.Event = field(default_factory=threading.Event)
    thread: threading.Thread | None = None
    refreshes: int = 0
    last_refresh_at: float | None = None
    last_token_expiry: str = ""
    last_error: str = ""


@dataclass
class _JobExitWatchEntry:
    slot: str
    runtime: str
    job_id: str
    policy: str = "on_finish"
    stop_event: threading.Event = field(default_factory=threading.Event)
    thread: threading.Thread | None = None
    last_status: str = "running"


class SlotLifecycleManager:
    """Thread-safe manager for bounded per-slot background tasks."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._keepalives: dict[str, _KeepaliveEntry] = {}
        self._drive_refreshers: dict[str, _DriveRefreshEntry] = {}
        self._job_watchers: dict[tuple[str, str], _JobExitWatchEntry] = {}

    # ------------------------------------------------------------------
    # Bounded keepalive
    # ------------------------------------------------------------------

    def set_keepalive(
        self,
        slot: str,
        runtime: str,
        session: str,
        minutes: int,
        *,
        auto_delete_on_expire: bool = False,
        probe_kernel_state: Callable[[str], str],
        ping_fn: Callable[[str], Any],
        delete_fn: Callable[[str, str], Any],
        interval_s: float = DEFAULT_KEEPALIVE_INTERVAL_S,
        delete_retry_backoff_s: Sequence[float] = DEFAULT_DELETE_RETRY_BACKOFF_S,
    ) -> dict[str, Any]:
        """Enable, update, or disable (minutes=0) bounded keepalive for `slot`."""
        mins = int(minutes)
        if mins < 0 or mins > MAX_KEEPALIVE_MINUTES:
            raise ValueError(
                f"keepalive_minutes must be between 0 and {MAX_KEEPALIVE_MINUTES}, got {mins}"
            )

        self.cancel_keepalive(slot)
        if mins == 0:
            return {"enabled": False, "keepalive_minutes": 0}

        now_mono = time.monotonic()
        now_epoch = time.time()
        duration_s = float(mins) * 60.0
        entry = _KeepaliveEntry(
            slot=slot,
            runtime=runtime,
            session=session,
            deadline_monotonic=now_mono + duration_s,
            deadline_epoch=now_epoch + duration_s,
            auto_delete_on_expire=bool(auto_delete_on_expire),
        )
        step_s = max(0.01, float(interval_s))

        def _loop() -> None:
            try:
                while not entry.stop_event.is_set():
                    remaining = entry.deadline_monotonic - time.monotonic()
                    if remaining <= 0:
                        break
                    wait_s = min(step_s, remaining)
                    if entry.stop_event.wait(wait_s):
                        return
                    if time.monotonic() >= entry.deadline_monotonic:
                        break
                    try:
                        kstate = probe_kernel_state(entry.runtime)
                    except Exception as exc:
                        with self._lock:
                            entry.last_error = redact_secrets(str(exc)[:200])
                        continue
                    if kstate in ("terminated", "none"):
                        return
                    if kstate == "busy":
                        with self._lock:
                            entry.skipped_busy += 1
                        continue
                    try:
                        ping_fn(entry.session)
                        with self._lock:
                            entry.pings += 1
                            entry.last_ping_at = time.time()
                            entry.last_error = ""
                    except Exception as exc:
                        with self._lock:
                            entry.last_error = redact_secrets(str(exc)[:200])

                if not entry.stop_event.is_set() and entry.auto_delete_on_expire:

                    def _record_ka_err(_attempt: int, err: str) -> None:
                        with self._lock:
                            entry.last_error = f"auto-delete failed: {err}"

                    delete_with_retries(
                        delete_fn,
                        entry.slot,
                        entry.runtime,
                        max_attempts=max(1, len(delete_retry_backoff_s)),
                        backoff_s=delete_retry_backoff_s,
                        stop_event=entry.stop_event,
                        on_error=_record_ka_err,
                    )
            finally:
                with self._lock:
                    if self._keepalives.get(entry.slot) is entry:
                        self._keepalives.pop(entry.slot, None)

        thread = threading.Thread(
            target=_loop,
            name=f"colab-keepalive-{slot}",
            daemon=True,
        )
        entry.thread = thread
        with self._lock:
            self._keepalives[slot] = entry
        thread.start()
        return {
            "enabled": True,
            "keepalive_minutes": mins,
            "keepalive_until": round(entry.deadline_epoch, 1),
            "auto_delete_on_expire": entry.auto_delete_on_expire,
        }

    def cancel_keepalive(self, slot: str) -> None:
        with self._lock:
            entry = self._keepalives.pop(slot, None)
        if entry is not None:
            entry.stop_event.set()

    # ------------------------------------------------------------------
    # Ephemeral Drive token auto-refresh
    # ------------------------------------------------------------------

    def set_drive_auto_refresh(
        self,
        slot: str,
        runtime: str,
        session: str,
        every_minutes: int,
        *,
        min_ttl_seconds: int,
        probe_kernel_state: Callable[[str], str],
        refresh_fn: Callable[[str, str, str, int], dict[str, Any]],
        interval_s: float | None = None,
        busy_retry_s: float = 60.0,
    ) -> dict[str, Any]:
        """Enable or disable (every_minutes=0) background Drive token hot-refresh for `slot`."""
        mins = int(every_minutes)
        if mins == 0:
            self.cancel_drive_auto_refresh(slot)
            return {"enabled": False, "auto_refresh_minutes": 0}
        if mins < MIN_DRIVE_AUTO_REFRESH_MINUTES or mins > MAX_DRIVE_AUTO_REFRESH_MINUTES:
            raise ValueError(
                f"auto_refresh_minutes must be 0 or between {MIN_DRIVE_AUTO_REFRESH_MINUTES} "
                f"and {MAX_DRIVE_AUTO_REFRESH_MINUTES}, got {mins}"
            )

        self.cancel_drive_auto_refresh(slot)
        entry = _DriveRefreshEntry(
            slot=slot,
            runtime=runtime,
            session=session,
            every_minutes=mins,
            min_ttl_seconds=max(0, int(min_ttl_seconds)),
        )
        step_s = max(0.01, float(mins * 60.0) if interval_s is None else float(interval_s))
        retry_s = max(0.01, min(step_s, float(busy_retry_s)))

        def _loop() -> None:
            wait_next = step_s
            try:
                while not entry.stop_event.is_set():
                    if entry.stop_event.wait(wait_next):
                        return
                    wait_next = step_s
                    try:
                        kstate = probe_kernel_state(entry.runtime)
                    except Exception as exc:
                        with self._lock:
                            entry.last_error = redact_secrets(str(exc)[:200])
                        wait_next = retry_s
                        continue
                    if kstate in ("terminated", "none"):
                        return
                    if kstate == "busy":
                        wait_next = retry_s
                        continue
                    try:
                        res = refresh_fn(
                            entry.slot,
                            entry.runtime,
                            entry.session,
                            entry.min_ttl_seconds,
                        )
                        with self._lock:
                            entry.refreshes += 1
                            entry.last_refresh_at = time.time()
                            entry.last_token_expiry = str(res.get("token_expiry", ""))
                            entry.last_error = ""
                    except Exception as exc:
                        with self._lock:
                            entry.last_error = redact_secrets(str(exc)[:200])
                        wait_next = retry_s
            finally:
                with self._lock:
                    if self._drive_refreshers.get(entry.slot) is entry:
                        self._drive_refreshers.pop(entry.slot, None)

        thread = threading.Thread(
            target=_loop,
            name=f"colab-drive-refresh-{slot}",
            daemon=True,
        )
        entry.thread = thread
        with self._lock:
            self._drive_refreshers[slot] = entry
        thread.start()
        return {
            "enabled": True,
            "auto_refresh_minutes": mins,
        }

    def cancel_drive_auto_refresh(self, slot: str) -> None:
        with self._lock:
            entry = self._drive_refreshers.pop(slot, None)
        if entry is not None:
            entry.stop_event.set()

    # ------------------------------------------------------------------
    # Detached job-exit auto-delete watcher
    # ------------------------------------------------------------------

    def watch_job_exit_delete(
        self,
        slot: str,
        runtime: str,
        job_id: str,
        *,
        policy: str = "on_finish",
        poll_status_fn: Callable[[str, str], dict[str, Any]],
        delete_fn: Callable[[str, str], Any],
        poll_interval_s: float = DEFAULT_JOB_WATCH_POLL_S,
        delete_retry_backoff_s: Sequence[float] = DEFAULT_DELETE_RETRY_BACKOFF_S,
    ) -> dict[str, Any]:
        """Watch detached `job_id` and delete `runtime` according to `policy`.

        Policies:
        - ``"never"``: cancel any existing watcher without deleting.
        - ``"on_finish"`` (default): delete on ``succeeded`` or ``failed``, preserving the VM
          if the job is manually ``killed``.
        - ``"on_success"``: delete only on ``succeeded``.
        - ``"always"``: delete on ``succeeded``, ``failed``, or ``killed``.
        """
        resolved_policy = validate_delete_policy(policy)
        key = (slot, job_id)
        with self._lock:
            prev = self._job_watchers.pop(key, None)
        if prev is not None:
            prev.stop_event.set()
        if resolved_policy == "never":
            return {"enabled": False, "policy": "never", "job_id": job_id}

        delete_statuses = JOB_DELETE_POLICIES[resolved_policy]
        entry = _JobExitWatchEntry(
            slot=slot,
            runtime=runtime,
            job_id=job_id,
            policy=resolved_policy,
        )
        step_s = max(0.01, float(poll_interval_s))

        def _loop() -> None:
            consecutive_missing = 0
            try:
                while not entry.stop_event.is_set():
                    if entry.stop_event.wait(step_s):
                        return
                    try:
                        meta = poll_status_fn(entry.runtime, entry.job_id)
                        consecutive_missing = 0
                    except FileNotFoundError:
                        consecutive_missing += 1
                        if consecutive_missing >= 5:
                            return
                        continue
                    except Exception:
                        continue
                    status = str(meta.get("status", "unknown"))
                    with self._lock:
                        entry.last_status = status
                    if status in TERMINAL_JOB_STATUSES:
                        if status in delete_statuses and not entry.stop_event.is_set():
                            delete_with_retries(
                                delete_fn,
                                entry.slot,
                                entry.runtime,
                                max_attempts=max(1, len(delete_retry_backoff_s)),
                                backoff_s=delete_retry_backoff_s,
                                stop_event=entry.stop_event,
                            )
                        return
            finally:
                with self._lock:
                    cur_key = (entry.slot, entry.job_id)
                    if self._job_watchers.get(cur_key) is entry:
                        self._job_watchers.pop(cur_key, None)

        thread = threading.Thread(
            target=_loop,
            name=f"colab-job-watch-{slot}-{job_id[:16]}",
            daemon=True,
        )
        entry.thread = thread
        with self._lock:
            self._job_watchers[key] = entry
        thread.start()
        return {"enabled": True, "policy": resolved_policy, "job_id": job_id}

    def cancel_job_watch(
        self,
        *,
        slot: str | None = None,
        runtime: str | None = None,
        job_id: str | None = None,
    ) -> list[str]:
        """Cancel job-exit auto-delete watchers matching the given filter."""
        with self._lock:
            matched = [
                k
                for k, e in self._job_watchers.items()
                if (slot is None or e.slot == slot)
                and (runtime is None or e.runtime == runtime)
                and (job_id is None or e.job_id == job_id)
            ]
            entries = [self._job_watchers.pop(k) for k in matched]
        for entry in entries:
            entry.stop_event.set()
        return sorted({entry.job_id for entry in entries})

    def update_session(self, slot: str, session: str) -> None:
        """Update cached session name on active keepalive and Drive auto-refresh entries."""
        with self._lock:
            ka = self._keepalives.get(slot)
            if ka is not None:
                ka.session = session
            dr = self._drive_refreshers.get(slot)
            if dr is not None:
                dr.session = session

    def rename_slot(self, old_slot: str, new_slot: str, *, swap: bool = False) -> None:
        """Atomically re-key active lifecycle controllers when a slot is renamed or swapped."""
        with self._lock:
            if swap:
                ka_old = self._keepalives.pop(old_slot, None)
                ka_new = self._keepalives.pop(new_slot, None)
                if ka_old is not None:
                    ka_old.slot = new_slot
                    self._keepalives[new_slot] = ka_old
                if ka_new is not None:
                    ka_new.slot = old_slot
                    self._keepalives[old_slot] = ka_new

                dr_old = self._drive_refreshers.pop(old_slot, None)
                dr_new = self._drive_refreshers.pop(new_slot, None)
                if dr_old is not None:
                    dr_old.slot = new_slot
                    self._drive_refreshers[new_slot] = dr_old
                if dr_new is not None:
                    dr_new.slot = old_slot
                    self._drive_refreshers[old_slot] = dr_new

                jw_old = [
                    self._job_watchers.pop(k) for k in list(self._job_watchers) if k[0] == old_slot
                ]
                jw_new = [
                    self._job_watchers.pop(k) for k in list(self._job_watchers) if k[0] == new_slot
                ]
                for item in jw_old:
                    item.slot = new_slot
                    self._job_watchers[(new_slot, item.job_id)] = item
                for item in jw_new:
                    item.slot = old_slot
                    self._job_watchers[(old_slot, item.job_id)] = item
                return

            ka = self._keepalives.pop(old_slot, None)
            if ka is not None:
                ka.slot = new_slot
                self._keepalives[new_slot] = ka

            dr = self._drive_refreshers.pop(old_slot, None)
            if dr is not None:
                dr.slot = new_slot
                self._drive_refreshers[new_slot] = dr

            jw_moved = [
                self._job_watchers.pop(k) for k in list(self._job_watchers) if k[0] == old_slot
            ]
            for item in jw_moved:
                item.slot = new_slot
                self._job_watchers[(new_slot, item.job_id)] = item

    # ------------------------------------------------------------------
    # Inspection & cleanup
    # ------------------------------------------------------------------

    def describe_slot(self, slot: str) -> dict[str, Any]:
        """Return sanitized live controller diagnostics for `slot`."""
        now_mono = time.monotonic()
        info: dict[str, Any] = {}
        with self._lock:
            ka = self._keepalives.get(slot)
            if ka is not None:
                rem_min = round(max(0.0, (ka.deadline_monotonic - now_mono) / 60.0), 1)
                ka_info: dict[str, Any] = {
                    "remaining_minutes": rem_min,
                    "auto_delete_on_expire": ka.auto_delete_on_expire,
                    "pings": ka.pings,
                }
                if ka.last_error:
                    ka_info["last_error"] = ka.last_error
                info["keepalive"] = ka_info

            dr = self._drive_refreshers.get(slot)
            if dr is not None:
                dr_info: dict[str, Any] = {
                    "every_minutes": dr.every_minutes,
                    "refreshes": dr.refreshes,
                }
                if dr.last_token_expiry:
                    dr_info["last_token_expiry"] = dr.last_token_expiry
                if dr.last_error:
                    dr_info["last_error"] = dr.last_error
                info["drive_auto_refresh"] = dr_info

            watched_entries = [w for (w_slot, _), w in self._job_watchers.items() if w_slot == slot]
            if watched_entries:
                info["auto_delete_on_jobs"] = sorted(w.job_id for w in watched_entries)
                info["auto_delete_policies"] = {
                    w.job_id: w.policy for w in sorted(watched_entries, key=lambda x: x.job_id)
                }
        return info

    def cancel_slot(self, slot: str) -> None:
        """Stop all background controllers attached to `slot`."""
        self.cancel_keepalive(slot)
        self.cancel_drive_auto_refresh(slot)
        with self._lock:
            keys = [k for k in self._job_watchers if k[0] == slot]
            entries = [self._job_watchers.pop(k) for k in keys]
        for entry in entries:
            entry.stop_event.set()

    def cancel_runtime(self, runtime: str) -> None:
        """Stop all background controllers attached to `runtime` across any slot."""
        with self._lock:
            ka_slots = [s for s, e in self._keepalives.items() if e.runtime == runtime]
            dr_slots = [s for s, e in self._drive_refreshers.items() if e.runtime == runtime]
            jw_keys = [k for k, e in self._job_watchers.items() if e.runtime == runtime]
            entries: list[Any] = [
                *(self._keepalives.pop(s) for s in ka_slots),
                *(self._drive_refreshers.pop(s) for s in dr_slots),
                *(self._job_watchers.pop(k) for k in jw_keys),
            ]
        for entry in entries:
            entry.stop_event.set()

    def close(self) -> None:
        """Stop all active background controllers cleanly on server shutdown."""
        with self._lock:
            entries: list[Any] = [
                *self._keepalives.values(),
                *self._drive_refreshers.values(),
                *self._job_watchers.values(),
            ]
            self._keepalives.clear()
            self._drive_refreshers.clear()
            self._job_watchers.clear()
        for entry in entries:
            entry.stop_event.set()
