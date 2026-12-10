"""Atomic, lock-protected multi-slot runtime state registry."""

from __future__ import annotations

import contextlib
import json
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from colab_headless_mcp.auth import write_private_json

if sys.platform != "win32":
    import fcntl


class StateStore:
    """Multi-slot Colab runtime registry persisted atomically with advisory file locking."""

    def __init__(self, state_file: Path, lock_file: Path | None = None) -> None:
        self._state_file = state_file
        self._lock_file = lock_file or state_file.with_suffix(".lock")
        self._thread_lock = threading.Lock()

    @contextlib.contextmanager
    def _locked(self) -> Iterator[None]:
        self._lock_file.parent.mkdir(parents=True, exist_ok=True)
        with self._thread_lock:
            if sys.platform != "win32":
                with self._lock_file.open("a+", encoding="utf-8") as lock_handle:
                    fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
                    try:
                        yield
                    finally:
                        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)
            else:
                yield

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
