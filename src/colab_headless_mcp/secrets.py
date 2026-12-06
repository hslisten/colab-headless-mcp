"""Allowlist-only local secret resolver for in-memory Colab kernel injection.

Secrets can ONLY be injected if the human operator explicitly allowlisted them in
the MCP server environment via:
- `COLAB_MCP_SECRET_MAP`: comma-separated `ENV_NAME=/path/to/0600_file` entries
- `COLAB_MCP_ALLOWED_ENV`: comma-separated local environment variable names

AI callers pass only the logical variable name (`name`); arbitrary paths or
non-allowlisted environment variables are always refused.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

ENV_NAME_RE = re.compile(r"^[A-Z_][A-Z0-9_]{0,127}$")


def validate_env_name(name: str) -> str:
    """Validate an environment variable identifier."""
    cleaned = name.strip()
    if not ENV_NAME_RE.match(cleaned):
        raise ValueError(
            f"Invalid environment variable name {name!r}: must match {ENV_NAME_RE.pattern}"
        )
    return cleaned


def parse_secret_map(raw: str | None = None) -> dict[str, Path]:
    """Parse `COLAB_MCP_SECRET_MAP` (`NAME=/path,NAME2=/path2`) into `{name: Path}`."""
    text = os.environ.get("COLAB_MCP_SECRET_MAP", "") if raw is None else raw
    mapping: dict[str, Path] = {}
    for item in text.split(","):
        cleaned = item.strip()
        if not cleaned:
            continue
        if "=" not in cleaned:
            raise ValueError(f"Invalid COLAB_MCP_SECRET_MAP entry {cleaned!r}; expected NAME=PATH")
        name, path_str = cleaned.split("=", 1)
        env_name = validate_env_name(name)
        mapping[env_name] = Path(path_str.strip()).expanduser()
    return mapping


def parse_allowed_env(raw: str | None = None) -> set[str]:
    """Parse `COLAB_MCP_ALLOWED_ENV` (`NAME1,NAME2`) into a set of allowed env var names."""
    text = os.environ.get("COLAB_MCP_ALLOWED_ENV", "") if raw is None else raw
    allowed: set[str] = set()
    for item in text.split(","):
        cleaned = item.strip()
        if cleaned:
            allowed.add(validate_env_name(cleaned))
    return allowed


def resolve_allowlisted_secret(
    name: str,
    *,
    secret_map: dict[str, Path] | None = None,
    allowed_env: set[str] | None = None,
) -> tuple[str, str]:
    """Resolve `(env_name, secret_value)` strictly from operator-configured allowlists."""
    env_name = validate_env_name(name)
    file_map = parse_secret_map() if secret_map is None else secret_map
    env_allowlist = parse_allowed_env() if allowed_env is None else allowed_env

    if env_name in env_allowlist:
        value = os.environ.get(env_name, "").strip()
        if value:
            return env_name, value

    if env_name in file_map:
        secret_file = file_map[env_name]
        if not secret_file.is_file():
            raise FileNotFoundError(f"Configured secret file missing for {env_name}: {secret_file}")
        if os.name == "posix" and (secret_file.stat().st_mode & 0o077):
            raise PermissionError(f"Secret file for {env_name} must have mode 0600: {secret_file}")
        value = secret_file.read_text(encoding="utf-8").strip()
        if not value:
            raise ValueError(f"Secret file for {env_name} is empty: {secret_file}")
        return env_name, value

    if env_name in env_allowlist:
        raise ValueError(f"Allowlisted environment variable {env_name} is unset or empty")

    raise PermissionError(
        f"Secret {env_name!r} is not allowlisted. Configure COLAB_MCP_SECRET_MAP "
        "or COLAB_MCP_ALLOWED_ENV in your MCP server environment."
    )


def build_secret_inject_code(env_name: str, secret_value: str) -> str:
    """Generate Colab kernel code that binds `env_name` in RAM without printing its value."""
    safe_name = validate_env_name(env_name)
    return (
        "import os\n"
        f"os.environ[{safe_name!r}] = {secret_value!r}\n"
        f"print('SECRET_SET:' + {safe_name!r})\n"
    )
