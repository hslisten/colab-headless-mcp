"""Tests for configuration paths, SPECS registry, and secret redaction."""

from __future__ import annotations

from pathlib import Path

import pytest

from colab_headless_mcp.config import (
    AUTO_GPU_ORDER,
    SPEC_ALIASES,
    SPECS,
    Settings,
    drive_setup_guide,
    parse_spec_candidates,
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
    assert custom_settings.drive_token_file == tmp_path / "custom" / "drive_token.json"
    assert "auth-drive" in drive_setup_guide(custom_settings.drive_token_file)


def test_auto_gpu_order_is_subset_of_specs():
    for spec_name in AUTO_GPU_ORDER:
        assert spec_name in SPECS
    summary = valid_specs_summary()
    assert summary.startswith("auto, ")
    for alias in SPEC_ALIASES:
        assert alias in summary
    for spec_name in SPECS:
        assert spec_name in summary


def test_parse_spec_candidates_handles_aliases_lists_and_rejects_unknown():
    cands, is_alias = parse_spec_candidates("gpu_best")
    assert is_alias is True
    assert cands == AUTO_GPU_ORDER

    cands2, is_alias2 = parse_spec_candidates("gpu_h100, gpu_a100_highmem, gpu_l4, gpu_h100")
    assert is_alias2 is False
    assert cands2 == ("gpu_h100", "gpu_a100_highmem", "gpu_l4")

    cands3, is_alias3 = parse_spec_candidates("cpu_best")
    assert is_alias3 is True
    assert cands3 == ("cpu_highmem", "cpu")

    with pytest.raises(ValueError, match="Unknown spec"):
        parse_spec_candidates("gpu_l4,gpu_fake99")


def test_redact_secrets_scrubs_tokens_jwts_and_explicit_values():
    fake_jwt = "eyJhbGciOiJFUzI1NiJ9.eyJhdWQiOiJncHUtbDQifQ.F5VSoOn2XCoJLeJz"
    raw = (
        "Authorization: Bearer super_secret_bearer_token_123 "
        "ya29.a0AfH6SMBxYz1234567890 1//0gAbCdEfGhIjKlMnOpQrStUvWx "
        f"{fake_jwt} "
        '{"access_token": "tok_abc", "refresh_token": "ref_xyz"} '
        "custom=my_private_api_key_999"
    )
    cleaned = redact_secrets(raw, extra_secrets=("my_private_api_key_999",))
    assert "super_secret_bearer_token_123" not in cleaned
    assert "ya29.a0AfH6SMBxYz1234567890" not in cleaned
    assert "1//0gAbCdEfGhIjKlMnOpQrStUvWx" not in cleaned
    assert fake_jwt not in cleaned
    assert "[REDACTED_JWT]" in cleaned
    assert "tok_abc" not in cleaned
    assert "ref_xyz" not in cleaned
    assert "my_private_api_key_999" not in cleaned
    assert "[REDACTED]" in cleaned

    extra_raw = "GOCSPX-AbCdEf1234567890 Authorization: token jupyter_secret_tok_99"
    extra_clean = redact_secrets(extra_raw)
    assert "GOCSPX-AbCdEf1234567890" not in extra_clean
    assert "jupyter_secret_tok_99" not in extra_clean
    assert "[REDACTED_CLIENT_SECRET]" in extra_clean

    from colab_headless_mcp.config import redact_value

    nested = redact_value({"a": ["ya29.tok_1234567890", {"b": "GOCSPX-1234567890ab"}]})
    assert "ya29.tok_1234567890" not in str(nested)
    assert "GOCSPX-1234567890ab" not in str(nested)
