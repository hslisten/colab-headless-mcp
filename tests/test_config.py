"""Tests for configuration paths, SPECS registry, and secret redaction."""

from __future__ import annotations

from pathlib import Path

from colab_headless_mcp.config import (
    AUTO_GPU_ORDER,
    SPECS,
    Settings,
    redact_secrets,
    valid_specs_summary,
)


def test_settings_env_override_and_xdg_fallback(monkeypatch, tmp_path: Path):
    monkeypatch.delenv("COLAB_MCP_CONFIG_DIR", raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    xdg_settings = Settings.from_env()
    assert xdg_settings.config_dir == tmp_path / "xdg" / "colab-headless-mcp"

    monkeypatch.setenv("COLAB_MCP_CONFIG_DIR", str(tmp_path / "custom"))
    custom_settings = Settings.from_env()
    assert custom_settings.config_dir == tmp_path / "custom"
    assert custom_settings.oauth_file == tmp_path / "custom" / "colab_oauth.json"


def test_auto_gpu_order_is_subset_of_specs():
    for spec_name in AUTO_GPU_ORDER:
        assert spec_name in SPECS
    summary = valid_specs_summary()
    assert summary.startswith("auto, ")
    for spec_name in SPECS:
        assert spec_name in summary


def test_redact_secrets_scrubs_tokens_and_explicit_values():
    raw = (
        'Authorization: Bearer super_secret_bearer_token_123 '
        'ya29.a0AfH6SMBxYz1234567890 1//0gAbCdEfGhIjKlMnOpQrStUvWx '
        '{"access_token": "tok_abc", "refresh_token": "ref_xyz"} '
        "custom=my_private_api_key_999"
    )
    cleaned = redact_secrets(raw, extra_secrets=("my_private_api_key_999",))
    assert "super_secret_bearer_token_123" not in cleaned
    assert "ya29.a0AfH6SMBxYz1234567890" not in cleaned
    assert "1//0gAbCdEfGhIjKlMnOpQrStUvWx" not in cleaned
    assert "tok_abc" not in cleaned
    assert "ref_xyz" not in cleaned
    assert "my_private_api_key_999" not in cleaned
    assert "[REDACTED]" in cleaned
