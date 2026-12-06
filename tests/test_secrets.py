"""Tests for allowlist-only secret resolution and Colab RAM injection."""

from __future__ import annotations

import ast
import os
from pathlib import Path

import pytest

from colab_headless_mcp import secrets


def test_rejects_unallowlisted_secrets_and_bad_names(monkeypatch):
    monkeypatch.delenv("COLAB_MCP_SECRET_MAP", raising=False)
    monkeypatch.delenv("COLAB_MCP_ALLOWED_ENV", raising=False)
    monkeypatch.setenv("PRIVATE_KEY", "do_not_expose")

    with pytest.raises(PermissionError, match="not allowlisted"):
        secrets.resolve_allowlisted_secret("PRIVATE_KEY")

    with pytest.raises(ValueError, match="Invalid environment variable"):
        secrets.validate_env_name("bad-name")


def test_resolves_from_secret_map_enforcing_0600_mode(tmp_path: Path, monkeypatch):
    secret_file = tmp_path / "api_key"
    secret_file.write_text("my_secret_value_123\n", encoding="utf-8")
    monkeypatch.delenv("COLAB_MCP_ALLOWED_ENV", raising=False)
    monkeypatch.setenv("COLAB_MCP_SECRET_MAP", f"DEMO_API_KEY={secret_file}")

    if os.name == "posix":
        os.chmod(secret_file, 0o644)
        with pytest.raises(PermissionError, match="0600"):
            secrets.resolve_allowlisted_secret("DEMO_API_KEY")
        os.chmod(secret_file, 0o600)

    name, value = secrets.resolve_allowlisted_secret("DEMO_API_KEY")
    assert name == "DEMO_API_KEY"
    assert value == "my_secret_value_123"


def test_resolves_from_allowed_env_and_generates_non_echoing_code(monkeypatch):
    monkeypatch.delenv("COLAB_MCP_SECRET_MAP", raising=False)
    monkeypatch.setenv("COLAB_MCP_ALLOWED_ENV", "HF_TOKEN,WANDB_API_KEY")
    monkeypatch.setenv("HF_TOKEN", "hf_super_secret")

    name, value = secrets.resolve_allowlisted_secret("HF_TOKEN")
    assert (name, value) == ("HF_TOKEN", "hf_super_secret")

    code = secrets.build_secret_inject_code(name, value)
    ast.parse(code)
    assert "SECRET_SET:" in code
    assert "print('hf_super_secret')" not in code
