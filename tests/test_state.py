"""Tests for atomic, locked multi-slot runtime state management."""

from __future__ import annotations

import json
import threading
from pathlib import Path

import pytest

from colab_headless_mcp.state import StateStore, resolve_runtime_name, resolve_slot_key


def test_legacy_flat_state_migrates_cleanly(tmp_path: Path):
    state_file = tmp_path / "state.json"
    state_file.write_text(
        json.dumps(
            {
                "runtime": "runtimes/rt-legacy",
                "session": "runtimes/rt-legacy/sessions/s1",
                "spec": "gpu_l4",
            }
        ),
        encoding="utf-8",
    )
    store = StateStore(state_file)
    loaded = store.load()
    assert loaded["default_slot"] == "gpu_l4"
    assert loaded["slots"]["gpu_l4"]["runtime"] == "runtimes/rt-legacy"
    assert resolve_runtime_name(store) == "runtimes/rt-legacy"


def test_concurrent_slot_updates_lose_zero_entries(tmp_path: Path):
    store = StateStore(tmp_path / "state.json", tmp_path / "state.lock")

    def _add_slot(i: int) -> None:
        def _mutate(reg: dict) -> None:
            reg.setdefault("slots", {})[f"slot-{i}"] = {
                "runtime": f"runtimes/rt-{i}",
                "session": f"runtimes/rt-{i}/sessions/s-{i}",
                "spec": "cpu_highmem",
            }

        store.update(_mutate)

    threads = [threading.Thread(target=_add_slot, args=(i,)) for i in range(12)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    final = store.load()
    assert len(final["slots"]) == 12
    assert resolve_runtime_name(store, slot="slot-7") == "runtimes/rt-7"


def test_slot_resolution_and_empty_cleanup(tmp_path: Path):
    store = StateStore(tmp_path / "state.json")
    store.save(
        {
            "default_slot": "gpu",
            "slots": {"gpu": {"runtime": "runtimes/r1", "spec": "gpu_l4"}},
        }
    )
    assert resolve_slot_key(store.load(), None, "gpu_l4") == "gpu"
    assert resolve_slot_key(store.load(), None, "auto") == "gpu"
    assert resolve_slot_key(store.load(), "custom", "auto") == "custom"

    store.save({"default_slot": "", "slots": {}})
    assert not (tmp_path / "state.json").exists()
    with pytest.raises(RuntimeError, match="No active runtime"):
        resolve_runtime_name(store)
