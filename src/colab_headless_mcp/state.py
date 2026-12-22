"""Atomic, lock-protected multi-slot runtime state registry."""

from __future__ import annotations

import contextlib
import json
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import IO, Any

from colab_headless_mcp.auth import write_private_json

if sys.platform != "win32":
    import fcntl


def acquire_exclusive_lock(fh: IO[Any], *, nonblocking: bool = False) -> bool:
    """Acquire a cross-platform exclusive advisory lock on an open file handle.

    Returns True if acquired, False if `nonblocking=True` and already held by another process.
    """
    if sys.platform != "win32":
        flags = fcntl.LOCK_EX | (fcntl.LOCK_NB if nonblocking else 0)
        try:
            fcntl.flock(fh.fileno(), flags)
            return True
        except BlockingIOError:
            return False

    import msvcrt

    # Windows msvcrt.locking requires at least 1 byte at offset 0.
    fh.seek(0, 2)
    if fh.tell() == 0:
        fh.write("0" if "b" not in getattr(fh, "mode", "") else b"0")
        fh.flush()
    fh.seek(0)
    mode = msvcrt.LK_NBLCK if nonblocking else msvcrt.LK_LOCK
    try:
        msvcrt.locking(fh.fileno(), mode, 1)
        return True
    except OSError:
        if nonblocking:
            return False
        raise


def release_lock(fh: IO[Any]) -> None:
    """Release an advisory lock previously obtained via `acquire_exclusive_lock`."""
    if sys.platform != "win32":
        with contextlib.suppress(OSError):
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        return

    import msvcrt

    with contextlib.suppress(OSError):
        fh.seek(0)
        msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)


def describe_persisted_lifecycle(
    entry: dict[str, Any],
    *,
    now: float | None = None,
) -> dict[str, Any]:
    """Convert a slot's persisted `lifecycle` dict into `status`/`list` diagnostic format."""
    lc = entry.get("lifecycle")
    if not isinstance(lc, dict):
        return {}
    ts = time.time() if now is None else float(now)
    info: dict[str, Any] = {}

    ka = lc.get("keepalive")
    if isinstance(ka, dict) and ka.get("deadline_epoch") is not None:
        deadline_epoch = float(ka["deadline_epoch"])
        rem_min = round(max(0.0, (deadline_epoch - ts) / 60.0), 1)
        ka_info: dict[str, Any] = {
            "remaining_minutes": rem_min,
            "auto_delete_on_expire": bool(ka.get("auto_delete_on_expire", False)),
            "pings": int(ka.get("pings", 0) or 0),
        }
        if ka.get("last_error"):
            ka_info["last_error"] = str(ka["last_error"])
        if ka.get("pending_delete"):
            ka_info["pending_delete"] = True
        info["keepalive"] = ka_info

    dr = lc.get("drive_auto_refresh")
    if isinstance(dr, dict) and int(dr.get("every_minutes", 0) or 0) > 0:
        dr_info: dict[str, Any] = {
            "every_minutes": int(dr["every_minutes"]),
            "refreshes": int(dr.get("refreshes", 0) or 0),
        }
        if dr.get("last_token_expiry"):
            dr_info["last_token_expiry"] = str(dr["last_token_expiry"])
        if dr.get("last_error"):
            dr_info["last_error"] = str(dr["last_error"])
        info["drive_auto_refresh"] = dr_info

    jw = lc.get("job_watches")
    if isinstance(jw, dict) and jw:
        job_ids = sorted(str(k) for k in jw)
        info["auto_delete_on_jobs"] = job_ids
        info["auto_delete_policies"] = {
            jid: str((jw.get(jid) or {}).get("policy", "on_finish")) for jid in job_ids
        }
        pending_errors = {
            jid: str((jw.get(jid) or {}).get("last_error", ""))
            for jid in job_ids
            if isinstance(jw.get(jid), dict)
            and ((jw.get(jid) or {}).get("pending_delete") or (jw.get(jid) or {}).get("last_error"))
        }
        if pending_errors:
            info["job_watch_errors"] = pending_errors
    return info


def has_active_lifecycle_policies(registry: dict[str, Any]) -> bool:
    """Return True if any managed slot has active keepalive, Drive refresh, or job watch."""
    slots = registry.get("slots") or {}
    for entry in slots.values():
        if not isinstance(entry, dict):
            continue
        lc = entry.get("lifecycle")
        if not isinstance(lc, dict):
            continue
        if isinstance(lc.get("keepalive"), dict) and lc["keepalive"]:
            return True
        if isinstance(lc.get("drive_auto_refresh"), dict) and lc["drive_auto_refresh"]:
            return True
        if isinstance(lc.get("job_watches"), dict) and lc["job_watches"]:
            return True
    return False


class StateStore:
    """Multi-slot Colab runtime registry persisted atomically with advisory file locking."""

    def __init__(self, state_file: Path, lock_file: Path | None = None) -> None:
        self._state_file = state_file
        self._lock_file = lock_file or state_file.with_suffix(".lock")
        self._thread_lock = threading.Lock()

    @contextlib.contextmanager
    def _locked(self) -> Iterator[None]:
        self._lock_file.parent.mkdir(parents=True, exist_ok=True)
        with self._thread_lock, self._lock_file.open("a+", encoding="utf-8") as lock_handle:
            acquire_exclusive_lock(lock_handle, nonblocking=False)
            try:
                yield
            finally:
                release_lock(lock_handle)

    def _read_unlocked(self) -> dict[str, Any]:
        try:
            raw = json.loads(self._state_file.read_text(encoding="utf-8"))
        except Exception:
            return {"default_slot": "", "slots": {}}
        if not isinstance(raw, dict):
            return {"default_slot": "", "slots": {}}
        if isinstance(raw.get("slots"), dict):
            slots = {
                k: v for k, v in raw["slots"].items() if isinstance(v, dict) and v.get("runtime")
            }
            default_slot = str(raw.get("default_slot") or "")
            if default_slot not in slots:
                default_slot = next(iter(slots), "")
            return {"default_slot": default_slot, "slots": slots}
        # Transparent migration for legacy single-runtime flat state files.
        if raw.get("runtime"):
            slot_key = str(raw.get("spec") or "default")
            now = time.time()
            entry = {
                "runtime": raw["runtime"],
                "session": raw.get("session", ""),
                "spec": raw.get("spec", ""),
                "created_at": raw.get("created_at", now),
                "updated_at": raw.get("updated_at", now),
            }
            return {"default_slot": slot_key, "slots": {slot_key: entry}}
        return {"default_slot": "", "slots": {}}

    def _write_unlocked(self, registry: dict[str, Any]) -> None:
        slots = {
            k: v
            for k, v in (registry.get("slots") or {}).items()
            if isinstance(v, dict) and v.get("runtime")
        }
        if not slots:
            with contextlib.suppress(OSError):
                self._state_file.unlink(missing_ok=True)
            return
        default_slot = str(registry.get("default_slot") or "")
        if default_slot not in slots:
            default_slot = next(iter(slots))
        default_entry = slots[default_slot]
        now = time.time()
        payload: dict[str, Any] = {
            "runtime": default_entry.get("runtime", ""),
            "session": default_entry.get("session", ""),
            "spec": default_entry.get("spec", ""),
            "created_at": default_entry.get("created_at", now),
            "updated_at": default_entry.get("updated_at", now),
            "default_slot": default_slot,
            "slots": slots,
        }
        write_private_json(self._state_file, payload)

    def load(self) -> dict[str, Any]:
        with self._locked():
            return self._read_unlocked()

    def save(self, registry: dict[str, Any]) -> None:
        with self._locked():
            self._write_unlocked(registry)

    def update(self, mutator: Callable[[dict[str, Any]], Any]) -> Any:
        """Atomically load, mutate, and persist state under an exclusive lock."""
        with self._locked():
            registry = self._read_unlocked()
            result = mutator(registry)
            self._write_unlocked(registry)
            return result


def resolve_slot_key(registry: dict[str, Any], slot: str | None, spec: str) -> str:
    """Determine which logical slot key should be used for a runtime request."""
    if slot and slot.strip():
        return slot.strip()
    slots = registry.get("slots") or {}
    if spec != "auto":
        for key, entry in slots.items():
            if entry.get("spec") == spec:
                return key
        return spec
    default_slot = str(registry.get("default_slot") or "")
    if default_slot and default_slot in slots:
        return default_slot
    return "default"


def resolve_runtime_name(
    store: StateStore,
    runtime: str | None = None,
    slot: str | None = None,
) -> str:
    """Resolve an explicit runtime name, named slot, or active default slot."""
    if runtime:
        return runtime if runtime.startswith("runtimes/") else f"runtimes/{runtime}"
    registry = store.load()
    slots = registry.get("slots") or {}
    if slot and slot.strip():
        entry = slots.get(slot.strip())
        if entry and entry.get("runtime"):
            return str(entry["runtime"])
        raise RuntimeError(f"Unknown or inactive slot '{slot}'; active slots: {list(slots)}")
    default_slot = str(registry.get("default_slot") or "")
    entry = slots.get(default_slot) if default_slot else None
    if entry and entry.get("runtime"):
        return str(entry["runtime"])
    raise RuntimeError("No active runtime; call ensure_runtime first or pass 'runtime'/'slot'")


def rename_slot(
    store: StateStore,
    old_slot: str,
    new_slot: str,
    *,
    swap: bool = False,
) -> dict[str, Any]:
    """Atomically rename a managed slot (or swap two active slots when `swap=True`)."""
    src = old_slot.strip()
    dst = new_slot.strip()
    if not src or not dst:
        raise ValueError("Both source slot and 'rename_to' must be non-empty")
    if src == dst:
        raise ValueError(f"Source and target slot are identical: {src!r}")

    def _mutate(registry: dict[str, Any]) -> dict[str, Any]:
        slots = registry.get("slots") or {}
        if src not in slots:
            raise KeyError(f"Unknown or inactive slot {src!r}; active slots: {list(slots)}")
        swapped = dst in slots
        if swapped and not swap:
            raise ValueError(
                f"Target slot {dst!r} already exists (runtime={slots[dst].get('runtime')}); "
                "pass swap=true to exchange the two slots or choose an unused slot name."
            )
        now = time.time()
        src_entry = dict(slots[src])
        src_entry["updated_at"] = now
        if swapped:
            dst_entry = dict(slots[dst])
            dst_entry["updated_at"] = now
            slots[dst] = src_entry
            slots[src] = dst_entry
            if registry.get("default_slot") == src:
                registry["default_slot"] = dst
            elif registry.get("default_slot") == dst:
                registry["default_slot"] = src
            return {
                "swapped": True,
                "old_slot": src,
                "slot": dst,
                "entry": src_entry,
                "other_entry": dst_entry,
            }
        del slots[src]
        slots[dst] = src_entry
        if registry.get("default_slot") == src:
            registry["default_slot"] = dst
        return {
            "swapped": False,
            "old_slot": src,
            "slot": dst,
            "entry": src_entry,
        }

    return store.update(_mutate)
